import 'package:camera/camera.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/theme/kemet_theme.dart';
import '../../../core/platform/device_settings.dart';
import '../../../core/widgets/kemet_widgets.dart';
import '../model/recognition.dart';
import '../model/recovery.dart';
import 'recovery_view.dart';

class CameraCapture {
  const CameraCapture(this.bytes, this.mode, {this.source = 'Camera'});
  final Uint8List bytes;
  final RecognitionMode mode;
  final String source;
}

class CameraView extends StatefulWidget {
  const CameraView({super.key, required this.mode});
  final RecognitionMode mode;

  @override
  State<CameraView> createState() => _CameraViewState();
}

class _CameraViewState extends State<CameraView> with WidgetsBindingObserver {
  CameraController? _controller;
  List<CameraDescription> _cameras = [];
  late RecognitionMode _mode = widget.mode;
  int _index = 0;
  bool _flash = false;
  bool _capturing = false;
  String? _error;
  RecoveryKind? _permissionError;
  int _generation = 0;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _initialize();
  }

  Future<void> _initialize() async {
    final generation = ++_generation;
    final previous = _controller;
    _controller = null;
    if (mounted) {
      setState(() {
        _error = null;
        _permissionError = null;
      });
    }
    await previous?.dispose();
    if (!mounted || generation != _generation) return;
    CameraController? next;
    try {
      _cameras = await availableCameras();
      if (_cameras.isEmpty) {
        throw CameraException('no_camera', 'No camera is available.');
      }
      if (_index >= _cameras.length) _index = 0;
      next = CameraController(
        _cameras[_index],
        ResolutionPreset.high,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.jpeg,
      );
      await next.initialize();
      if (!mounted || generation != _generation) {
        await next.dispose();
        return;
      }
      setState(() {
        _controller = next;
        _flash = false;
      });
    } on CameraException catch (exception) {
      await next?.dispose();
      if (mounted && generation == _generation) {
        setState(() {
          if (exception.code.toLowerCase().contains('access')) {
            _permissionError = RecoveryKind.cameraPermission;
          } else {
            _error = 'Camera unavailable. Choose an image from your gallery.';
          }
        });
      }
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.inactive) {
      _generation++;
      final controller = _controller;
      setState(() => _controller = null);
      controller?.dispose();
    } else if (state == AppLifecycleState.resumed) {
      _initialize();
    }
  }

  Future<void> _capture() async {
    final controller = _controller;
    if (controller == null || _capturing) return;
    setState(() => _capturing = true);
    try {
      final photo = await controller.takePicture();
      final bytes = await photo.readAsBytes();
      if (mounted) Navigator.pop(context, CameraCapture(bytes, _mode));
    } on CameraException {
      if (mounted) {
        setState(() {
          _error = 'Could not capture the photo. Try again.';
          _capturing = false;
        });
      }
    }
  }

  Future<void> _gallery() async {
    try {
      final photo = await ImagePicker().pickImage(
        source: ImageSource.gallery,
        imageQuality: 95,
        maxWidth: 3000,
        maxHeight: 3000,
      );
      if (photo == null) return;
      final bytes = await photo.readAsBytes();
      if (mounted) {
        Navigator.pop(context, CameraCapture(bytes, _mode, source: 'Gallery'));
      }
    } on PlatformException {
      if (mounted) {
        setState(() => _permissionError = RecoveryKind.galleryPermission);
      }
    }
  }

  Future<void> _toggleFlash() async {
    final controller = _controller;
    if (controller == null) return;
    try {
      await controller.setFlashMode(_flash ? FlashMode.off : FlashMode.torch);
      if (mounted) setState(() => _flash = !_flash);
    } on CameraException {
      if (mounted) {
        ScaffoldMessenger.of(context)
            .showSnackBar(const SnackBar(content: Text('Flash unavailable.')));
      }
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _generation++;
    _controller?.dispose();
    super.dispose();
  }

  Widget _control(String asset, VoidCallback? onPressed, {String? label}) =>
      IconButton(
        onPressed: onPressed,
        tooltip: label,
        style: IconButton.styleFrom(
          backgroundColor: KemetColors.camera.withValues(alpha: .65),
        ),
        icon: glyphIcon(asset, size: 23),
      );

  @override
  Widget build(BuildContext context) {
    final controller = _controller;
    if (_permissionError case final kind?) {
      return RecoveryView(
        kind: kind,
        onPrimary: () => openDeviceSettings(context),
        onSecondary: kind == RecoveryKind.cameraPermission
            ? _gallery
            : _initialize,
      );
    }
    return Scaffold(
      backgroundColor: KemetColors.camera,
      body: Stack(
        fit: StackFit.expand,
        children: [
          if (controller != null && controller.value.isInitialized)
            Center(child: CameraPreview(controller))
          else if (_error == null)
            const Center(child: CircularProgressIndicator(color: Colors.white)),
          if (_error != null)
            Center(
              child: Padding(
                padding: const EdgeInsets.all(28),
                child: Text(
                  _error!,
                  textAlign: TextAlign.center,
                  style: const TextStyle(color: Colors.white),
                ),
              ),
            ),
          SafeArea(
            child: Padding(
              padding: const EdgeInsets.fromLTRB(20, 8, 20, 20),
              child: Column(
                children: [
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      _control(
                        '355dfe5e5051f3ee.svg',
                        () => Navigator.pop(context),
                        label: 'Back',
                      ),
                      Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 13,
                          vertical: 7,
                        ),
                        decoration: BoxDecoration(
                          color: KemetColors.camera.withValues(alpha: .66),
                          borderRadius: BorderRadius.circular(24),
                        ),
                        child: Text(
                          _mode.label,
                          style: const TextStyle(
                            color: Colors.white,
                            fontSize: 12,
                          ),
                        ),
                      ),
                      _control(
                        '1015b211da90b986.svg',
                        _toggleFlash,
                        label: 'Flash',
                      ),
                    ],
                  ),
                  const Spacer(),
                  if (controller != null) ...[
                    SizedBox(
                      width: _mode == RecognitionMode.page
                          ? double.infinity
                          : 210,
                      height: _mode == RecognitionMode.page ? 270 : 210,
                      child: Stack(
                        children: [
                          for (final (alignment, asset) in [
                            (Alignment.topLeft, 'eae44c02d15137b7.svg'),
                            (Alignment.topRight, '07d794cf5dd720a9.svg'),
                            (Alignment.bottomLeft, 'a1f98301a425ad86.svg'),
                            (Alignment.bottomRight, 'f9c7211e616d599a.svg'),
                          ])
                            Align(
                              alignment: alignment,
                              child: glyphIcon(asset, size: 25),
                            ),
                        ],
                      ),
                    ),
                    const SizedBox(height: 12),
                    DecoratedBox(
                      decoration: BoxDecoration(
                        color: KemetColors.camera.withValues(alpha: .66),
                        borderRadius: BorderRadius.circular(24),
                      ),
                      child: Padding(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 12,
                          vertical: 5,
                        ),
                        child: Text(
                          _mode == RecognitionMode.page
                              ? 'Keep the inscription inside the frame.'
                              : 'Center one sign inside the guide.',
                          style: const TextStyle(
                            color: Colors.white,
                            fontSize: 12,
                          ),
                        ),
                      ),
                    ),
                  ],
                  const Spacer(),
                  Container(
                    height: 96,
                    decoration: BoxDecoration(
                      color: KemetColors.camera.withValues(alpha: .66),
                      borderRadius: BorderRadius.circular(30),
                    ),
                    padding: const EdgeInsets.symmetric(horizontal: 20),
                    child: Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        _control(
                          '0c2c2f086f769c1d.svg',
                          _gallery,
                          label: 'Gallery',
                        ),
                        GestureDetector(
                          onTap: _capture,
                          child: Container(
                            width: 74,
                            height: 74,
                            padding: const EdgeInsets.all(5),
                            decoration: BoxDecoration(
                              shape: BoxShape.circle,
                              border: Border.all(color: Colors.white, width: 2),
                            ),
                            child: const DecoratedBox(
                              decoration: BoxDecoration(
                                shape: BoxShape.circle,
                                color: Colors.white,
                              ),
                            ),
                          ),
                        ),
                        _control(
                          'd8ac5e0cb9a380a6.svg',
                          _cameras.length > 1
                              ? () {
                                  _index = (_index + 1) % _cameras.length;
                                  _initialize();
                                }
                              : null,
                          label: 'Switch camera',
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 8),
                  ModeControl(
                    mode: _mode,
                    onChanged: (mode) => setState(() => _mode = mode),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
