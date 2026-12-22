import 'dart:convert';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:kemet/core/network/api_client.dart';
import 'package:kemet/core/network/api_config.dart';
import 'package:kemet/core/theme/kemet_theme.dart';
import 'package:kemet/core/widgets/kemet_widgets.dart';
import 'package:kemet/features/connection/model/server_status.dart';
import 'package:kemet/features/recognition/model/recognition.dart';
import 'package:kemet/features/recognition/model/recovery.dart';
import 'package:kemet/features/recognition/view/recognition_view.dart';
import 'package:kemet/features/recognition/view/recovery_view.dart';
import 'package:kemet/features/recognition/view_model/recognition_view_model.dart';
import 'package:kemet/features/results/view/results_view.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  late RecognitionViewModel model;
  late ApiClient api;
  late RecognitionResult result;

  setUpAll(() async {
    for (final family in ['Inter', 'Manrope']) {
      await (FontLoader(
        family,
      )..addFont(rootBundle.load('assets/fonts/$family.ttf'))).load();
    }
  });

  setUp(() async {
    SharedPreferences.setMockInitialValues({});
    api = ApiClient(ApiConfig(await SharedPreferences.getInstance()));
    model = RecognitionViewModel(api);
    final data = await rootBundle.load(KemetAssets.page);
    model.image = RecognitionImage(
      Uint8List.sublistView(data),
      source: 'Inscription',
    );
    model.phase = ProcessingPhase.analyzing;
    final sample = jsonDecode(
      File('../backend/handoff/mock_responses.json').readAsStringSync(),
    ) as Map<String, dynamic>;
    model.updateCatalog(
      ModelCatalog.fromJson(sample['models'] as Map<String, dynamic>),
    );
    result = RecognitionResult.fromJson(sample['page'] as Map<String, dynamic>);
    addTearDown(() {
      model.dispose();
      api.close();
    });
  });

  for (final width in [360.0, 390.0, 430.0]) {
    testWidgets(
      'M04 renders preview, processing, results and recovery at ${width.toInt()} dp',
      (tester) async {
        tester.view.devicePixelRatio = 1;
        tester.view.physicalSize = Size(width, 844);
        tester.view.padding = const FakeViewPadding(top: 24, bottom: 24);
        addTearDown(tester.view.resetDevicePixelRatio);
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetPadding);
        final key = GlobalKey();
        final output = Platform.environment['KEMET_REVIEW_OUTPUT'];
        final screens = <(String, Widget, String)>[
          (
            'preview',
            RecognitionView(
              model: model,
              onRetake: () async => false,
              onReplace: () async => false,
              onSettings: () {},
              onDone: () {},
            ),
            'Analyze Image',
          ),
          ('processing', ProcessingView(model: model), 'Cancel'),
          (
            'results',
            ResultsView(model: model, result: result, onDone: () {}),
            'Scan Another Image',
          ),
          (
            'error',
            RecoveryView(kind: RecoveryKind.busy, onPrimary: () {}),
            'Try Again',
          ),
        ];
        for (final (name, screen, action) in screens) {
          await tester.pumpWidget(
            MaterialApp(
              theme: kemetTheme(),
              home: RepaintBoundary(key: key, child: screen),
            ),
          );
          await tester.runAsync(() async {
            await precacheImage(
              MemoryImage(model.image!.bytes),
              key.currentContext!,
            );
          });
          await tester.pump(const Duration(milliseconds: 100));
          expect(tester.takeException(), isNull, reason: '$name at $width');
          expect(find.text(action).hitTestable(), findsOneWidget);
          if (output != null) {
            await tester.runAsync(() async {
              final boundary =
                  key.currentContext!.findRenderObject()
                      as RenderRepaintBoundary;
              final rendered = await boundary.toImage(pixelRatio: 1);
              final bytes = await rendered.toByteData(
                format: ui.ImageByteFormat.png,
              );
              await Directory(output).create(recursive: true);
              await File('$output/${width.toInt()}-$name.png')
                  .writeAsBytes(bytes!.buffer.asUint8List());
              rendered.dispose();
            });
          }
        }
        await tester.pumpWidget(const SizedBox());
      },
    );
  }
}
