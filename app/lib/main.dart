import 'dart:async';

import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'core/network/api_client.dart';
import 'core/network/api_config.dart';
import 'core/platform/device_settings.dart';
import 'core/theme/kemet_theme.dart';
import 'features/connection/view/connection_view.dart';
import 'features/connection/view_model/connection_view_model.dart';
import 'features/home/view/home_view.dart';
import 'features/onboarding/view/onboarding_view.dart';
import 'features/recognition/model/recognition.dart';
import 'features/recognition/model/recovery.dart';
import 'features/recognition/view/camera_view.dart';
import 'features/recognition/view/recognition_view.dart';
import 'features/recognition/view/recovery_view.dart';
import 'features/recognition/view_model/recognition_view_model.dart';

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
  late final _api = ApiClient(widget.config);
  late final _connection = ConnectionViewModel(widget.config, _api);
  late final _recognition = RecognitionViewModel(
    _api,
    refreshCapabilities: () => _connection.testConnection(_connection.address),
  );
  late bool _onboardingComplete = widget.config.onboardingComplete;

  @override
  void initState() {
    super.initState();
    _connection.addListener(_syncCatalog);
  }

  void _syncCatalog() => _recognition.updateCatalog(_connection.status?.models);

  @override
  void dispose() {
    _connection.removeListener(_syncCatalog);
    _recognition.dispose();
    _connection.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Kemet',
    debugShowCheckedModeBanner: false,
    theme: kemetTheme(),
    home: _onboardingComplete
        ? _KemetHome(connection: _connection, recognition: _recognition)
        : OnboardingView(
            onComplete: () {
              unawaited(widget.config.completeOnboarding());
              setState(() => _onboardingComplete = true);
            },
          ),
  );
}

class _KemetHome extends StatefulWidget {
  const _KemetHome({required this.connection, required this.recognition});
  final ConnectionViewModel connection;
  final RecognitionViewModel recognition;
  @override
  State<_KemetHome> createState() => _KemetHomeState();
}

class _KemetHomeState extends State<_KemetHome> {
  bool _settings = false;
  bool _picking = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) {
        unawaited(widget.connection.saveAndCheck(widget.connection.address));
      }
    });
  }

  void _error(String message) {
    if (mounted) {
      ScaffoldMessenger.of(context)
          .showSnackBar(SnackBar(content: Text(message)));
    }
  }

  Future<bool> _camera() async {
    if (_picking) return false;
    _picking = true;
    try {
      final capture = await Navigator.push<CameraCapture>(
        context,
        MaterialPageRoute(
          builder: (_) => CameraView(mode: widget.recognition.mode),
        ),
      );
      if (capture == null || !mounted) return false;
      widget.recognition.setMode(capture.mode);
      return await _setImage(capture.bytes, capture.source);
    } finally {
      _picking = false;
    }
  }

  Future<bool> _gallery() async {
    if (_picking) return false;
    _picking = true;
    try {
      final file = await ImagePicker().pickImage(
        source: ImageSource.gallery,
        imageQuality: 95,
        maxWidth: 3000,
        maxHeight: 3000,
      );
      if (file == null || !mounted) return false;
      return await _setImage(await file.readAsBytes(), 'Gallery');
    } on PlatformException {
      if (!mounted) return false;
      final useCamera = await Navigator.push<bool>(
        context,
        MaterialPageRoute(
          builder: (recoveryContext) => RecoveryView(
            kind: RecoveryKind.galleryPermission,
            onPrimary: () => openDeviceSettings(recoveryContext),
            onSecondary: () => Navigator.pop(recoveryContext, true),
          ),
        ),
      );
      if (useCamera == true && mounted) {
        _picking = false;
        return await _camera();
      }
      return false;
    } finally {
      _picking = false;
    }
  }

  Future<bool> _setImage(Uint8List bytes, String source) async {
    final success = await widget.recognition.setImage(bytes, source);
    if (success || !mounted) return success;
    final retry = await Navigator.push<bool>(
      context,
      MaterialPageRoute(
        builder: (recoveryContext) => RecoveryView(
          kind: widget.recognition.failure?.kind ?? RecoveryKind.invalidImage,
          onPrimary: () => Navigator.pop(recoveryContext, true),
        ),
      ),
    );
    if (retry == true && mounted) {
      _picking = false;
      return await _gallery();
    }
    return false;
  }

  Future<void> _example(
    String asset,
    RecognitionMode mode,
    String source,
  ) async {
    if (_picking) return;
    _picking = true;
    bool ready = false;
    try {
      final data = await rootBundle.load(asset);
      if (!mounted) return;
      widget.recognition.setMode(mode);
      ready = await _setImage(
        data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes),
        source,
      );
    } catch (_) {
      _error('Example image unavailable.');
    } finally {
      _picking = false;
    }
    if (ready && mounted) _review();
  }

  void _review() {
    if (!mounted) return;
    Navigator.push(
      context,
      MaterialPageRoute(
        builder: (_) => RecognitionView(
          model: widget.recognition,
          onRetake: _camera,
          onReplace: _gallery,
          onSettings: () => Navigator.push(
            context,
            MaterialPageRoute(
              builder: (_) => Scaffold(
                appBar: AppBar(),
                body: ConnectionView(
                  viewModel: widget.connection,
                  recognition: widget.recognition,
                ),
              ),
            ),
          ),
          onDone: () {
            Navigator.of(context).popUntil((route) => route.isFirst);
            setState(() => _settings = false);
          },
        ),
      ),
    );
  }

  Future<void> _startCamera() async {
    if (await _camera() && mounted) _review();
  }

  Future<void> _startGallery() async {
    if (await _gallery() && mounted) _review();
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    body: SafeArea(
      child: _settings
          ? ConnectionView(
              viewModel: widget.connection,
              recognition: widget.recognition,
            )
          : HomeView(
              connection: widget.connection,
              recognition: widget.recognition,
              onCamera: _startCamera,
              onGallery: _startGallery,
              onSettings: () => setState(() => _settings = true),
              onExample: _example,
            ),
    ),
    bottomNavigationBar: KemetNavigation(
      settings: _settings,
      onHome: () => setState(() => _settings = false),
      onScan: _startCamera,
      onSettings: () => setState(() => _settings = true),
    ),
  );
}
