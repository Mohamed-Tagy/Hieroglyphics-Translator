import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:kemet/core/network/api_config.dart';
import 'package:kemet/features/connection/model/server_status.dart';
import 'package:kemet/features/connection/view/connection_view.dart';
import 'package:kemet/features/connection/view_model/connection_view_model.dart';
import 'package:kemet/features/recognition/view_model/recognition_view_model.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'recognition_regressions_test.dart' show TestApiClient, catalog;

void main() {
  const activeAddress = 'http://a.test:8000';
  const candidateAddress = 'http://b.test:8000';
  late ApiConfig config;
  late TestApiClient api;
  late ConnectionViewModel connection;
  late RecognitionViewModel recognition;

  setUp(() async {
    SharedPreferences.setMockInitialValues({'server_url': activeAddress});
    config = ApiConfig(await SharedPreferences.getInstance());
    api = TestApiClient(config);
    connection = ConnectionViewModel(config, api);
    recognition = RecognitionViewModel(api);
    void sync() => recognition.updateCatalog(connection.status?.models);
    connection.addListener(sync);
    addTearDown(() {
      connection.removeListener(sync);
      recognition.dispose();
      connection.dispose();
    });
  });

  Future<void> openSettings(WidgetTester tester) async {
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: ConnectionView(viewModel: connection, recognition: recognition),
        ),
      ),
    );
    await tester.pumpAndSettle();
  }

  Future<void> enterAndTest(WidgetTester tester, String address) async {
    await tester.enterText(find.byType(EditableText), address);
    await tester.tap(find.text('Test Connection'));
    await tester.pumpAndSettle();
  }

  testWidgets('Edited endpoint must not inherit a previous probe result', (
    tester,
  ) async {
    await openSettings(tester);
    await enterAndTest(tester, candidateAddress);
    expect(connection.testedAddress, candidateAddress);
    expect(connection.address, activeAddress);
    final ready = find.textContaining('Page recognition: Ready');
    expect(ready, findsOneWidget);
    expect(find.textContaining('Tested, unsaved address'), findsOneWidget);

    // Equivalent spelling still refers to the tested address.
    await tester.enterText(find.byType(EditableText), 'b.test:8000/');
    await tester.pumpAndSettle();
    expect(ready, findsOneWidget);

    await tester.enterText(find.byType(EditableText), 'http://c.test:8000');
    await tester.pumpAndSettle();
    expect(api.checks, 1);
    expect(ready, findsNothing);
    expect(find.text('Untested'), findsOneWidget);
    expect(config.baseUrl, activeAddress);
  });

  testWidgets(
    'Leaving an unsaved degraded probe restores active endpoint state',
    (tester) async {
      final base = catalog(yoloAvailable: false);
      final active = ServerStatus(
        const ServerHealth(
          status: HealthStatus.degraded,
          cropReady: true,
          pageReady: false,
        ),
        base.models,
      );
      api.status = active;
      await connection.testConnection(activeAddress);
      await openSettings(tester);
      expect(
        find.textContaining('Page recognition: Unavailable'),
        findsOneWidget,
      );

      api.status = base;
      await enterAndTest(tester, candidateAddress);
      expect(find.text('Limited availability'), findsOneWidget);
      expect(find.textContaining('Tested, unsaved address'), findsOneWidget);
      expect(find.textContaining('Page recognition: Ready'), findsOneWidget);
      expect(connection.status, same(active));
      expect(recognition.catalog, same(active.models));

      await tester.pumpWidget(const SizedBox());
      await openSettings(tester);
      expect(
        tester.widget<EditableText>(find.byType(EditableText)).controller.text,
        activeAddress,
      );
      expect(
        find.textContaining('Page recognition: Unavailable'),
        findsOneWidget,
      );
      expect(find.textContaining('Tested, unsaved address'), findsNothing);
      expect(find.textContaining('Page recognition: Ready'), findsNothing);
      expect(api.checkedAddresses, [activeAddress, candidateAddress]);
      expect(config.baseUrl, activeAddress);
    },
  );

  testWidgets(
    'Failed probe is scoped to its input and leaves active state intact',
    (tester) async {
      final active = api.status;
      await connection.testConnection(activeAddress);
      await openSettings(tester);
      api.nextCheckError = DioException(
        requestOptions: RequestOptions(path: '/health'),
        type: DioExceptionType.connectionTimeout,
      );
      await enterAndTest(tester, candidateAddress);
      expect(find.text('Timeout'), findsOneWidget);
      expect(find.textContaining('No response.'), findsOneWidget);
      expect(find.textContaining('Page recognition:'), findsNothing);
      expect(connection.status, same(active));
      expect(recognition.catalog, same(active.models));

      await tester.enterText(find.byType(EditableText), 'http://c.test:8000');
      await tester.pumpAndSettle();
      expect(find.text('Untested'), findsOneWidget);
      expect(find.text('Timeout'), findsNothing);
      expect(find.textContaining('No response.'), findsNothing);

      await tester.enterText(find.byType(EditableText), activeAddress);
      await tester.pumpAndSettle();
      expect(find.textContaining('Page recognition: Ready'), findsOneWidget);
      expect(api.checks, 2);
      expect(config.baseUrl, activeAddress);
    },
  );

  testWidgets('Invalid address message does not follow a different candidate', (
    tester,
  ) async {
    await openSettings(tester);
    await enterAndTest(tester, 'http://');
    expect(find.text('Invalid address'), findsOneWidget);
    expect(find.textContaining('Enter a valid HTTP or HTTPS'), findsOneWidget);
    expect(api.checks, 0);
    await tester.enterText(find.byType(EditableText), candidateAddress);
    await tester.pumpAndSettle();
    expect(find.text('Untested'), findsOneWidget);
    expect(find.textContaining('Enter a valid HTTP or HTTPS'), findsNothing);
    expect(config.baseUrl, activeAddress);
  });

  testWidgets(
    'Saving a tested address changes the active upload endpoint and readiness',
    (tester) async {
      final active = api.status;
      await connection.testConnection(activeAddress);
      await openSettings(tester);
      final candidate = catalog(yoloAvailable: false);
      api.status = candidate;
      await enterAndTest(tester, candidateAddress);
      expect(config.baseUrl, activeAddress);
      expect(recognition.catalog, same(active.models));

      await tester.tap(find.text('Save'));
      await tester.pumpAndSettle();
      expect(config.baseUrl, candidateAddress);
      expect(connection.status, same(candidate));
      expect(recognition.catalog, same(candidate.models));
      expect(find.text('Active server: $candidateAddress'), findsOneWidget);
      expect(find.textContaining('Tested, unsaved address'), findsNothing);
      expect(api.checkedAddresses, [
        activeAddress,
        candidateAddress,
        candidateAddress,
      ]);

      await tester.pumpWidget(const SizedBox());
      await openSettings(tester);
      expect(
        tester.widget<EditableText>(find.byType(EditableText)).controller.text,
        candidateAddress,
      );
      expect(find.text('Active server: $candidateAddress'), findsOneWidget);
      expect(find.text('Limited availability'), findsOneWidget);
    },
  );
}
