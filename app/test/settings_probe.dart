import 'package:flutter_test/flutter_test.dart';
import 'package:kemet/core/network/api_config.dart';
import 'package:kemet/features/connection/view/connection_view.dart';
import 'package:kemet/features/connection/view_model/connection_view_model.dart';
import 'package:kemet/features/recognition/view_model/recognition_view_model.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'recognition_regressions_test.dart' show TestApiClient;

void main() {
  testWidgets('Edited endpoint must not inherit a previous probe result', (
    tester,
  ) async {
    SharedPreferences.setMockInitialValues({'server_url': 'http://a.test:8000'});
    final config = ApiConfig(await SharedPreferences.getInstance());
    final api = TestApiClient(config);
    final connection = ConnectionViewModel(config, api);
    final recognition = RecognitionViewModel(api);
    addTearDown(connection.dispose);
    addTearDown(recognition.dispose);
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: ConnectionView(viewModel: connection, recognition: recognition),
        ),
      ),
    );
    final input = find.byType(EditableText);
    await tester.enterText(input, 'http://b.test:8000');
    await tester.tap(find.text('Test Connection'));
    await tester.pumpAndSettle();
    expect(connection.testedAddress, 'http://b.test:8000');
    expect(connection.address, 'http://a.test:8000');
    final ready = find.textContaining('Page recognition: Ready');
    expect(ready, findsOneWidget);
    await tester.enterText(input, 'http://c.test:8000');
    await tester.pumpAndSettle();
    expect(api.checks, 1);
    expect(ready, findsNothing);
  });
}
