import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:dio/dio.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:kemet/core/network/api_client.dart';
import 'package:kemet/core/network/api_config.dart';
import 'package:kemet/core/theme/kemet_theme.dart';
import 'package:kemet/features/connection/model/server_status.dart';
import 'package:kemet/features/connection/view_model/connection_view_model.dart';
import 'package:kemet/features/recognition/model/recognition.dart';
import 'package:kemet/features/recognition/model/recovery.dart';
import 'package:kemet/features/recognition/view/camera_view.dart';
import 'package:kemet/features/recognition/view/recognition_view.dart';
import 'package:kemet/features/recognition/view/recovery_view.dart';
import 'package:kemet/features/recognition/view_model/recognition_view_model.dart';
import 'package:kemet/features/results/view/results_view.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

Map<String, dynamic> fixture(String name) =>
    jsonDecode(File('../backend/handoff/$name.json').readAsStringSync())
        as Map<String, dynamic>;

ServerStatus catalog({required bool yoloAvailable}) {
  final data = fixture('sample_responses/models');
  final yolo = (data['detectors'] as List).singleWhere(
    (model) => model['id'] == 'yolo',
  );
  yolo['available'] = yoloAvailable;
  yolo['reason'] = yoloAvailable ? null : 'Weights unavailable';
  return ServerStatus(
    ServerHealth.fromJson(fixture('sample_responses/health')),
    ModelCatalog.fromJson(data),
  );
}

class TestApiClient extends ApiClient {
  TestApiClient(super.config);
  int checks = 0;
  int predictions = 0;
  final requests = <RecognitionImage>[];
  final checkedAddresses = <String?>[];
  final classifiers = <String>[];
  Object? nextCheckError;
  final detectors = <String?>[];
  final tokens = <CancelToken>[];
  ServerStatus status = catalog(yoloAvailable: true);
  Object? nextError;
  Completer<RecognitionResult>? delayed;
  RecognitionResult? responseOverride;
  RecognitionResult get response => RecognitionResult.fromJson(
    fixture('mock_responses')['page'] as Map<String, dynamic>,
  );

  @override
  Future<ServerStatus> checkConnection({String? address}) async {
    checks++;
    checkedAddresses.add(address);
    final error = nextCheckError;
    nextCheckError = null;
    if (error != null) throw error;
    return status;
  }

  @override
  Future<RecognitionResult> predict({
    required RecognitionImage image,
    required RecognitionMode mode,
    required String classifier,
    String? detector,
    required CancelToken cancelToken,
    Duration timeout = const Duration(minutes: 3),
    void Function(int, int)? onSendProgress,
    void Function(int, int)? onReceiveProgress,
  }) async {
    predictions++;
    classifiers.add(classifier);
    requests.add(image);
    detectors.add(detector);
    tokens.add(cancelToken);
    final error = nextError;
    nextError = null;
    if (error != null) throw error;
    if (delayed case final pending?) return pending.future;
    return responseOverride ?? response;
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  late ApiConfig config;
  late TestApiClient client;
  late ConnectionViewModel connection;
  late RecognitionViewModel model;

  setUp(() async {
    SharedPreferences.setMockInitialValues({
      'server_url': 'http://localhost:8000',
    });
    config = ApiConfig(await SharedPreferences.getInstance());
    client = TestApiClient(config);
    connection = ConnectionViewModel(config, client);
    model = RecognitionViewModel(
      client,
      refreshCapabilities: () => connection.testConnection(connection.address),
    );
    void sync() => model.updateCatalog(connection.status?.models);
    connection.addListener(sync);
    final data = await rootBundle.load('assets/figma/d898293b2bb8ce5b.png');
    model.image = RecognitionImage(Uint8List.sublistView(data));
    await connection.testConnection(connection.address);
    addTearDown(() {
      connection.removeListener(sync);
      model.dispose();
      connection.dispose();
    });
  });

  test('503 refreshes capabilities once, keeps image and selection, supports manual retry', () async {
    final image = model.image;
    expect(model.detector, 'yolo');
    final request = RequestOptions(path: '/predict/page');
    client.status = catalog(yoloAvailable: false);
    client.nextError = DioException(
      requestOptions: request,
      type: DioExceptionType.badResponse,
      response: Response(
        requestOptions: request,
        statusCode: 503,
        data: {
          'error': {'code': 'model_unavailable', 'message': 'YOLO unavailable'},
        },
      ),
    );
    expect(await model.analyze(), isNull);
    expect(client.predictions, 1);
    expect(
      client.checks,
      2,
    ); // initial connection and exactly one failure refresh
    expect(model.failure?.code, 'model_unavailable');
    expect(model.failure?.kind, RecoveryKind.modelUnavailable);
    expect(model.image, same(image));
    expect(model.detector, 'yolo');
    expect(model.availabilityReason, 'Weights unavailable');
    expect(model.canAnalyze, isFalse);
    model.setMode(RecognitionMode.crop);
    expect(model.canAnalyze, isTrue);
    model.setMode(RecognitionMode.page);
    model.selectModels(model.classifier, 'contour');
    expect(model.canAnalyze, isTrue);
    expect(await model.analyze(), isNotNull);
    expect(client.predictions, 2);
    expect(client.detectors, ['yolo', 'contour']);
    expect(
      client.requests.every((request) => identical(request, image)),
      isTrue,
    );
    expect(model.failure, isNull);
  });

  testWidgets(
    'Unavailable model cannot be applied; explicit reselection enables Apply',
    (tester) async {
      client.status = catalog(yoloAvailable: false);
      await connection.testConnection(connection.address);
      await tester.pumpWidget(
        MaterialApp(
          theme: kemetTheme(),
          home: ModelSelectionView(model: model),
        ),
      );
      final apply = find.widgetWithText(FilledButton, 'Apply Settings');
      expect(tester.widget<FilledButton>(apply).onPressed, isNull);
      await tester.tap(find.text('Classical Contours'));
      await tester.pump();
      expect(tester.widget<FilledButton>(apply).onPressed, isNotNull);
      expect(model.detector, 'yolo');
    },
  );

  test(
    'Offline request permits manual retry without changing the image',
    () async {
      final image = model.image;
      client.nextError = DioException(
        requestOptions: RequestOptions(path: '/predict/page'),
        type: DioExceptionType.connectionError,
      );
      expect(await model.analyze(), isNull);
      expect(model.failure?.kind, RecoveryKind.disconnected);
      expect(model.image, same(image));
      expect(client.predictions, 1);
      expect(await model.analyze(), isNotNull);
      expect(client.predictions, 2);
      expect(model.image, same(image));
    },
  );

  testWidgets('Timeout recovery opens settings without a new upload', (
    tester,
  ) async {
    client.nextError = DioException(
      requestOptions: RequestOptions(path: '/predict/page'),
      type: DioExceptionType.receiveTimeout,
    );
    var settingsOpened = 0;
    final image = model.image;
    await tester.pumpWidget(
      MaterialApp(
        theme: kemetTheme(),
        home: RecognitionView(
          model: model,
          onRetake: () async => false,
          onReplace: () async => false,
          onSettings: () => settingsOpened++,
          onDone: () {},
        ),
      ),
    );
    await tester.tap(find.text('Analyze Image'));
    await tester.pumpAndSettle();
    expect(find.text('Connection timed out'), findsOneWidget);
    expect(find.text('Open Settings'), findsOneWidget);
    await tester.tap(find.text('Open Settings'));
    await tester.pumpAndSettle();
    expect(settingsOpened, 1);
    expect(client.predictions, 1);
    expect(client.checks, 1);
    expect(model.image, same(image));
    expect(find.text('Review Image'), findsOneWidget);
  });

  testWidgets(
    'Comparison refreshes after 503 and retains the successful row without retry',
    (tester) async {
      final original = RecognitionResult.fromJson(
        fixture('sample_responses/hog-svm_crop'),
      );
      model.result = original;
      final image = model.image;
      final selection = model.classifier;
      final first = Completer<RecognitionResult>();
      client.delayed = first;
      await tester.pumpWidget(
        MaterialApp(
          theme: kemetTheme(),
          home: ComparisonView(model: model),
        ),
      );
      expect(client.classifiers, ['hog-svm']);

      final limited = fixture('sample_responses/models');
      final dino = (limited['classifiers'] as List).singleWhere(
        (row) => row['id'] == 'dino-ft',
      );
      dino['available'] = false;
      dino['reason'] = 'DINO unavailable';
      client.status = ServerStatus(
        client.status.health,
        ModelCatalog.fromJson(limited),
      );
      final request = RequestOptions(path: '/predict/crop');
      client.nextError = DioException(
        requestOptions: request,
        type: DioExceptionType.badResponse,
        response: Response(
          requestOptions: request,
          statusCode: 503,
          data: {
            'error': {
              'code': 'model_unavailable',
              'message': 'DINO unavailable',
            },
          },
        ),
      );
      client.delayed = null;
      first.complete(original);
      await tester.pumpAndSettle();

      expect(client.classifiers, ['hog-svm', 'dino-ft']);
      expect(client.predictions, 2);
      expect(client.checks, 2);
      expect(
        client.requests.every((request) => identical(request, image)),
        isTrue,
      );
      expect(find.text(original.label!), findsOneWidget);
      expect(find.text('DINO unavailable'), findsOneWidget);
      expect(
        model.catalog!.classifiers
            .singleWhere((option) => option.id == 'dino-ft')
            .available,
        isFalse,
      );
      expect(model.classifier, selection);
      expect(model.result, same(original));
      expect(model.failure, isNull);
    },
  );

  testWidgets(
    'Leaving comparison cancels the pending upload and skips late refresh',
    (tester) async {
      final pending = Completer<RecognitionResult>();
      client.delayed = pending;
      await tester.pumpWidget(
        MaterialApp(
          theme: kemetTheme(),
          home: ComparisonView(model: model),
        ),
      );
      expect(client.predictions, 1);
      await tester.pumpWidget(const SizedBox());
      expect(client.tokens.single.isCancelled, isTrue);
      final request = RequestOptions(path: '/predict/crop');
      pending.completeError(
        DioException(
          requestOptions: request,
          type: DioExceptionType.badResponse,
          response: Response(
            requestOptions: request,
            statusCode: 503,
            data: {
              'error': {'code': 'model_unavailable', 'message': 'Late failure'},
            },
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(client.predictions, 1);
      expect(client.checks, 1);
      expect(tester.takeException(), isNull);
    },
  );

  test('Cancel ignores a late response and allows a new request', () async {
    final pending = Completer<RecognitionResult>();
    client.delayed = pending;
    final first = model.analyze();
    expect(model.busy, isTrue);
    expect(await model.analyze(), isNull);
    expect(client.predictions, 1);
    model.cancel();
    expect(client.tokens.single.isCancelled, isTrue);
    expect(model.busy, isFalse);
    client.delayed = null;
    final fresh = await model.analyze();
    pending.complete(client.response);
    expect(await first, isNull);
    expect(model.result, same(fresh));
    expect(model.busy, isFalse);
    expect(model.error, isNull);
  });

  test('EXIF-rotated portrait is encoded using oriented dimensions', () {
    final input = img.Image(width: 40, height: 20);
    input.exif.imageIfd.orientation = 6;
    final output = img.decodeJpg(normalizeImage(img.encodeJpg(input)))!;
    expect(output.width, 20);
    expect(output.height, 40);
    expect(output.exif.imageIfd.orientation, anyOf(isNull, equals(1)));
  });

  test(
    'Preserves capture source and cancellation retains the current image',
    () async {
      final bytes = model.image!.bytes;
      final shutter = CameraCapture(bytes, RecognitionMode.page);
      final cameraGallery = CameraCapture(
        bytes,
        RecognitionMode.crop,
        source: 'Gallery',
      );
      expect(shutter.source, 'Camera');
      expect(cameraGallery.source, 'Gallery');
      expect(await model.setImage(bytes, cameraGallery.source), isTrue);
      expect(model.image!.source, 'Gallery');
      final selected = model.image;
      model.cancel();
      expect(model.image, same(selected));
    },
  );

  test('Partial rows and missing metadata preserve null fields and errors', () {
    final data = fixture('mock_responses')['page'] as Map<String, dynamic>;
    final row = (data['detections'] as List).first as Map<String, dynamic>;
    row['status'] = 'classifier_error';
    row['predicted_label'] = null;
    row['classifier_score'] = null;
    row['reason'] = 'classifier failed';
    data['total_classified'] = 0;
    data['total_errors'] = 1;
    final parsed = RecognitionResult.fromJson(data);
    expect(parsed.totalErrors, 1);
    expect(parsed.totalClassified, 0);
    expect(parsed.detections.first.label, isNull);
    expect(parsed.detections.first.classifierScore, isNull);
    expect(parsed.detections.first.reason, 'classifier failed');
    expect(parsed.detections.first.glossary, isNull);
    expect(
      signRect(parsed.detections.first, parsed.imageSize).isEmpty,
      isFalse,
    );
  });

  testWidgets(
    'Partial results and successful empty results use different recovery screens',
    (tester) async {
      final data = fixture('mock_responses')['page'] as Map<String, dynamic>;
      final row = (data['detections'] as List).first as Map<String, dynamic>;
      row['status'] = 'classifier_error';
      row['predicted_label'] = null;
      row['classifier_score'] = null;
      row['reason'] = 'Classifier unavailable';
      data['total_classified'] = 0;
      data['total_errors'] = 1;
      client.responseOverride = RecognitionResult.fromJson(data);
      await tester.pumpWidget(
        MaterialApp(
          theme: kemetTheme(),
          home: RecognitionView(
            model: model,
            onRetake: () async => false,
            onReplace: () async => false,
            onSettings: () {},
            onDone: () {},
          ),
        ),
      );
      await tester.tap(find.text('Analyze Image'));
      await tester.pumpAndSettle();
      expect(find.text('Some signs were not identified'), findsOneWidget);
      await tester.tap(find.text('View Partial Results'));
      await tester.pumpAndSettle();
      expect(find.text('Recognition Results'), findsOneWidget);
      expect(find.text('1 detected · 0 identified'), findsOneWidget);
      final context = tester.element(find.text('Recognition Results'));
      Navigator.pop(context);
      await tester.pumpAndSettle();
      client.responseOverride = RecognitionResult.fromJson(
        fixture('mock_responses')['empty_page'] as Map<String, dynamic>,
      );
      await tester.tap(find.text('Analyze Image'));
      await tester.pumpAndSettle();
      expect(find.text('No signs detected'), findsOneWidget);
      expect(find.text('Some signs were not identified'), findsNothing);
    },
  );

  testWidgets('Zoom and pan map the topmost overlapping detection once', (
    tester,
  ) async {
    final data = fixture('mock_responses')['page'] as Map<String, dynamic>;
    final rows = data['detections'] as List;
    rows.add({...rows.first as Map<String, dynamic>, 'id': 'overlap'});
    data['total_detections'] = 2;
    final result = RecognitionResult.fromJson(data);
    final transform = TransformationController();
    addTearDown(transform.dispose);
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
              transformationController: transform,
              onSelect: (row) => selected = row,
            ),
          ),
        ),
      ),
    );
    final origin = tester.getTopLeft(find.byType(InteractiveViewer));
    transform.value = Matrix4.diagonal3Values(2, 2, 1)
      ..setTranslationRaw(-40, -60, 0);
    await tester.pump();
    await tester.tapAt(origin + const Offset(80, 94)); // 2 * (60,77) - (40,60)
    expect(selected?.id, 'overlap');
    selected = null;
    await tester.tapAt(origin + const Offset(10, 10));
    expect(selected, isNull);
  });

  for (final size in [const Size(360, 640), const Size(640, 360)]) {
    testWidgets(
      'Processing Cancel remains reachable at $size with larger text',
      (tester) async {
        tester.view.devicePixelRatio = 1;
        tester.view.physicalSize = size;
        tester.view.padding = const FakeViewPadding(top: 24, bottom: 24);
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);
        addTearDown(tester.view.resetPadding);
        await tester.pumpWidget(
          MaterialApp(
            theme: kemetTheme(),
            builder: (context, child) => MediaQuery(
              data: MediaQuery.of(context)
                  .copyWith(textScaler: const TextScaler.linear(1.3)),
              child: child!,
            ),
            home: ProcessingView(model: model),
          ),
        );
        expect(tester.takeException(), isNull);
        expect(find.text('Cancel').hitTestable(), findsOneWidget);
      },
    );
  }

  testWidgets('Recovery uses the correct busy, timeout and model messages', (
    tester,
  ) async {
    for (final (kind, title, action) in [
      (RecoveryKind.busy, 'Server is busy', 'Try Again'),
      (RecoveryKind.timeout, 'Connection timed out', 'Open Settings'),
      (
        RecoveryKind.modelUnavailable,
        'Model unavailable',
        'Choose Another Model',
      ),
    ]) {
      await tester.pumpWidget(
        MaterialApp(
          theme: kemetTheme(),
          home: RecoveryView(kind: kind, onPrimary: () {}),
        ),
      );
      expect(find.text(title), findsOneWidget);
      expect(find.text(action), findsOneWidget);
    }
  });
}
