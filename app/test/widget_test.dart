import 'dart:convert';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'package:kemet/core/network/api_client.dart';
import 'package:kemet/core/network/api_config.dart';
import 'package:kemet/core/theme/kemet_theme.dart';
import 'package:kemet/core/widgets/kemet_widgets.dart';
import 'package:kemet/features/connection/model/server_status.dart';
import 'package:kemet/features/connection/view/connection_view.dart';
import 'package:kemet/features/connection/view_model/connection_view_model.dart';
import 'package:kemet/features/home/view/home_view.dart';
import 'package:kemet/features/recognition/model/recognition.dart';
import 'package:kemet/features/recognition/view_model/recognition_view_model.dart';
import 'package:kemet/features/results/view/results_view.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  setUpAll(() async {
    for (final family in ['Inter', 'Manrope']) {
      final loader = FontLoader(family)
        ..addFont(rootBundle.load('assets/fonts/$family.ttf'));
      await loader.load();
    }
  });

  Future<(ConnectionViewModel, RecognitionViewModel)> models() async {
    SharedPreferences.setMockInitialValues({
      'server_url': 'http://192.168.1.10:8000',
    });
    final config = ApiConfig(await SharedPreferences.getInstance());
    final api = ApiClient(config);
    return (ConnectionViewModel(config, api), RecognitionViewModel(api));
  }

  testWidgets('Settings opens with saved server URL', (tester) async {
    final (connection, recognition) = await models();
    await tester.pumpWidget(
      MaterialApp(
        theme: kemetTheme(),
        home: Scaffold(
          body: ConnectionView(viewModel: connection, recognition: recognition),
        ),
      ),
    );
    final input = tester.widget<EditableText>(find.byType(EditableText));
    expect(input.controller.text, 'http://192.168.1.10:8000');
    expect(find.text('Test Connection'), findsOneWidget);
    await tester.pumpWidget(const SizedBox());
    recognition.dispose();
    connection.dispose();
  });

  testWidgets('Home matches mobile layout and supports glyph mode', (
    tester,
  ) async {
    tester.view.devicePixelRatio = 1;
    tester.view.physicalSize = const Size(390, 844);
    tester.view.padding = const FakeViewPadding(top: 24, bottom: 24);
    addTearDown(tester.view.resetPadding);
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    final (connection, recognition) = await models();
    final key = GlobalKey();
    await tester.pumpWidget(
      MaterialApp(
        theme: kemetTheme(),
        home: RepaintBoundary(
          key: key,
          child: Scaffold(
            body: SafeArea(
              child: HomeView(
                connection: connection,
                recognition: recognition,
                onCamera: () {},
                onGallery: () {},
                onSettings: () {},
                onExample: (_, _, _) {},
              ),
            ),
            bottomNavigationBar: KemetNavigation(
              settings: false,
              onHome: () {},
              onScan: () {},
              onSettings: () {},
            ),
          ),
        ),
      ),
    );
    await tester.runAsync(() async {
      for (final asset in [
        KemetAssets.hero,
        KemetAssets.page,
        KemetAssets.painted,
        KemetAssets.glyph,
      ]) {
        await precacheImage(AssetImage(asset), key.currentContext!);
      }
    });
    await tester.pumpAndSettle();
    expect(find.text('Scan an Inscription'), findsOneWidget);
    if (Platform.environment['KEMET_CAPTURE_PREVIEW'] == '1') {
      await tester.runAsync(() async {
        final boundary =
            key.currentContext!.findRenderObject() as RenderRepaintBoundary;
        final image = await boundary.toImage(pixelRatio: 2);
        final bytes = await image.toByteData(format: ui.ImageByteFormat.png);
        await File('/tmp/kemet-home-preview.png')
            .writeAsBytes(bytes!.buffer.asUint8List());
      });
    }
    await tester.tap(find.text('Single Glyph'));
    await tester.pumpAndSettle();
    expect(find.text('Scan a Single Glyph'), findsOneWidget);
    expect(recognition.mode, RecognitionMode.crop);
    expect(tester.takeException(), isNull);
    await tester.pumpWidget(const SizedBox());
    recognition.dispose();
    connection.dispose();
  });

  test('Normalizes an address and rejects invalid paths', () {
    expect(ApiConfig.normalize('192.168.1.10/'), 'http://192.168.1.10:8000');
    expect(
      ApiConfig.normalize('http://192.168.1.10:9000'),
      'http://192.168.1.10:9000',
    );
    expect(() => ApiConfig.normalize('http://host/api'), throwsFormatException);
  });

  test('Decodes the shared API fixtures without filling missing metadata', () {
    final data = jsonDecode(
      File('../backend/handoff/mock_responses.json').readAsStringSync(),
    ) as Map<String, dynamic>;
    final models = ModelCatalog.fromJson(
      data['models'] as Map<String, dynamic>,
    );
    expect(models.classifiers.first.available, true);
    expect(models.classifiers.last.available, false);
    final result = RecognitionResult.fromJson(
      data['page'] as Map<String, dynamic>,
    );
    expect(result.totalClassified, 1);
    expect(result.detections.first.glossary, isNull);
    expect(
      signRect(result.detections.first, result.imageSize),
      const Rect.fromLTWH(100, 50, 200, 100),
    );
    final empty = RecognitionResult.fromJson(
      data['empty_page'] as Map<String, dynamic>,
    );
    expect(empty.detections, isEmpty);
    final crop = RecognitionResult.fromJson(
      data['crop'] as Map<String, dynamic>,
    );
    expect(crop.top5, isNull);
    expect(crop.score, 0.83);
  });

  test('Decodes real Windows backend response samples', () {
    Map<String, dynamic> read(String name) => jsonDecode(
      File('../backend/handoff/sample_responses/$name.json').readAsStringSync(),
    ) as Map<String, dynamic>;

    final health = ServerHealth.fromJson(read('health'));
    final catalog = ModelCatalog.fromJson(read('models'));
    expect(health.cropReady, isTrue);
    expect(
      catalog.classifiers.map((model) => model.id),
      containsAll(['hog-svm', 'dino-ft']),
    );
    expect(
      catalog.detectors.map((model) => model.id),
      containsAll(['contour', 'yolo']),
    );

    for (final id in ['hog-svm', 'dino-ft']) {
      final crop = RecognitionResult.fromJson(read('${id}_crop'));
      expect(crop.classifier, id);
      expect(crop.label, isNotEmpty);
      expect(crop.score, inInclusiveRange(0, 1));
      final page = RecognitionResult.fromJson(read('contour_${id}_page'));
      expect(page.classifier, id);
      expect(page.detector, 'contour');
      expect(page.detections.length, page.totalDetections);
    }
  });

  test('Normalizes bundled input into JPEG bytes', () async {
    TestWidgetsFlutterBinding.ensureInitialized();
    final asset = await rootBundle.load('assets/figma/d898293b2bb8ce5b.png');
    final bytes = normalizeImage(asset.buffer.asUint8List());
    expect(bytes, isA<Uint8List>());
    expect(bytes.take(2), [255, 216]);
  });
}
