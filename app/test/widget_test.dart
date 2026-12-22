import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'package:kemet/core/network/api_config.dart';
import 'package:kemet/main.dart';

void main() {
  testWidgets('Kemet opens the connection setup', (tester) async {
    SharedPreferences.setMockInitialValues({
      'server_url': 'http://192.168.1.10:8000',
    });
    final config = ApiConfig(await SharedPreferences.getInstance());
    await tester.pumpWidget(KemetApp(config: config));
    expect(find.text('Kemet'), findsOneWidget);
    final input = tester.widget<EditableText>(find.byType(EditableText));
    expect(input.controller.text, 'http://192.168.1.10:8000');
    expect(find.text('Save & test'), findsOneWidget);
  });

  test('Normalizes an address and rejects invalid paths', () {
    expect(ApiConfig.normalize('192.168.1.10/'), 'http://192.168.1.10:8000');
    expect(
      ApiConfig.normalize('http://192.168.1.10:9000'),
      'http://192.168.1.10:9000',
    );
    expect(() => ApiConfig.normalize('http://host/api'), throwsFormatException);
  });
}
