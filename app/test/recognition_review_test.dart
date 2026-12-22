import 'dart:convert';
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:kemet/core/network/api_client.dart';
import 'package:kemet/core/network/api_config.dart';
import 'package:kemet/features/connection/model/server_status.dart';
import 'package:kemet/features/recognition/model/recognition.dart';
import 'package:kemet/features/recognition/view/recognition_view.dart';
import 'package:kemet/features/recognition/view_model/recognition_view_model.dart';
import 'package:kemet/features/results/view/results_view.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

Map<String, dynamic> fixture(String path) =>
    jsonDecode(File('../backend/handoff/$path.json').readAsStringSync())
        as Map<String, dynamic>;

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  late RecognitionViewModel model;
  setUp(() async {
    SharedPreferences.setMockInitialValues({});
    final api = ApiClient(ApiConfig(await SharedPreferences.getInstance()));
    addTearDown(api.close);
    final data = await rootBundle.load('assets/figma/d898293b2bb8ce5b.png');
    model = RecognitionViewModel(api)
      ..image = RecognitionImage(Uint8List.sublistView(data));
    addTearDown(model.dispose);
  });

  test('Reconnect blocks a lost detector without silently switching it', () {
    final sample = fixture('sample_responses/models');
    final limited = ModelCatalog.fromJson(sample);
    sample['detectors'].last['available'] = true;
    sample['detectors'].last['reason'] = null;
    model.updateCatalog(ModelCatalog.fromJson(sample));
    expect(model.detector, 'yolo');
    expect(model.canAnalyze, isTrue);
    model.updateCatalog(null);
    expect(model.canAnalyze, isFalse);
    model.updateCatalog(limited);
    expect(model.detector, 'yolo');
    expect(model.canAnalyze, isFalse);
    model.setMode(RecognitionMode.crop);
    expect(model.canAnalyze, isTrue);
    model.setMode(RecognitionMode.page);
    model.selectModels(model.classifier, 'contour');
    expect(model.canAnalyze, isTrue);
  });

  testWidgets('Landscape box taps account for vertical letterboxing', (
    tester,
  ) async {
    final result = RecognitionResult.fromJson(
      fixture('mock_responses')['page'],
    );
    Detection? selected;
    await tester.pumpWidget(
      MaterialApp(
        home: Center(
          child: SizedBox(
            width: 300,
            child: ResultImage(
              image: model.image!,
              result: result,
              showBoxes: true,
              onSelect: (row) => selected = row,
            ),
          ),
        ),
      ),
    );
    final origin = tester.getTopLeft(find.byType(InteractiveViewer));
    await tester.tapAt(origin + const Offset(60, 30));
    expect(selected, isNull);
    await tester.tapAt(origin + const Offset(60, 77));
    expect(selected, same(result.detections.first));
  });

  for (final height in [640.0, 844.0]) {
    testWidgets('Processing keeps Cancel reachable at height $height', (
      tester,
    ) async {
      tester.view.devicePixelRatio = 1;
      tester.view.physicalSize = Size(360, height);
      tester.view.padding = const FakeViewPadding(top: 24, bottom: 24);
      addTearDown(tester.view.resetPadding);
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      await tester.pumpWidget(MaterialApp(home: ProcessingView(model: model)));
      expect(tester.takeException(), isNull);
      expect(find.text('Cancel').hitTestable(), findsOneWidget);
    });
  }
}
