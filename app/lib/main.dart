import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'core/network/api_client.dart';
import 'core/network/api_config.dart';
import 'features/connection/view/connection_view.dart';
import 'features/connection/view_model/connection_view_model.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final config = ApiConfig(await SharedPreferences.getInstance());
  runApp(KemetApp(config: config));
}

class KemetApp extends StatefulWidget {
  const KemetApp({super.key, required this.config});

  final ApiConfig config;

  @override
  State<KemetApp> createState() => _KemetAppState();
}

class _KemetAppState extends State<KemetApp> {
  late final _connection = ConnectionViewModel(
    widget.config,
    ApiClient(widget.config),
  );

  @override
  void dispose() {
    _connection.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Kemet',
    debugShowCheckedModeBanner: false,
    home: ConnectionView(viewModel: _connection),
  );
}
