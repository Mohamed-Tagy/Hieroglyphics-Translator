import 'package:material_ui/material_ui.dart';

import '../../../core/theme/kemet_theme.dart';
import '../../../core/widgets/kemet_widgets.dart';
import '../model/recovery.dart';

class RecoveryView extends StatelessWidget {
  const RecoveryView({
    super.key,
    required this.kind,
    required this.onPrimary,
    this.onSecondary,
    this.label,
    this.detail,
  });

  final RecoveryKind kind;
  final VoidCallback onPrimary;
  final VoidCallback? onSecondary;
  final String? label;
  final String? detail;

  @override
  Widget build(BuildContext context) {
    final (section, title, message, icon, action, secondary) = switch (kind) {
      RecoveryKind.noDetections => (
        'IMAGE REVIEW',
        'No signs detected',
        'Try a closer photo with clearer lighting and less background.',
        '6640dcd1783cb46e.svg',
        'Try Another Image',
        'Back',
      ),
      RecoveryKind.disconnected => (
        'WI-FI CONNECTION',
        'Server disconnected',
        'Connect your phone and recognition server to the same Wi-Fi network.',
        '9a64ac06509293e1.svg',
        'Open Settings',
        'Back',
      ),
      RecoveryKind.busy => (
        'RECOGNITION',
        'Server is busy',
        'The server is handling another request. Your selected image is still ready to analyze.',
        'a8d795ffd326f2a9.svg',
        'Try Again',
        'Back',
      ),
      RecoveryKind.timeout => (
        'WI-FI CONNECTION',
        'Connection timed out',
        'Check that the server is running and your phone is on the same Wi-Fi network.',
        '9a64ac06509293e1.svg',
        'Retry Connection',
        'Back',
      ),
      RecoveryKind.invalidImage => (
        'IMAGE REVIEW',
        'This image cannot be opened',
        'Choose an undamaged JPEG or PNG to continue.',
        '16697e39d01a71de.svg',
        'Choose Another Image',
        'Back',
      ),
      RecoveryKind.imageTooLarge => (
        'IMAGE REVIEW',
        'Image is too large',
        'Choose a smaller photo or crop the region with the signs, then try again.',
        '16697e39d01a71de.svg',
        'Choose a Smaller Image',
        'Back',
      ),
      RecoveryKind.cameraPermission => (
        'DEVICE PERMISSION',
        'Camera access is off',
        'Allow camera access in device Settings or choose a photo from your gallery.',
        '27065c78623a93e9.svg',
        'Open Device Settings',
        'Choose from Gallery',
      ),
      RecoveryKind.galleryPermission => (
        'DEVICE PERMISSION',
        'Photo access is off',
        'Allow photo access in device Settings, use the system picker, or take a new photo.',
        '16697e39d01a71de.svg',
        'Open Device Settings',
        'Open Camera',
      ),
      RecoveryKind.modelUnavailable => (
        'MODEL AVAILABILITY',
        'Model unavailable',
        'The connected server does not support the selected model. Choose another available option.',
        '40859a2494801756.svg',
        'Choose Another Model',
        'Back',
      ),
      RecoveryKind.missingGlossary => (
        'SIGN INFORMATION',
        'No description available',
        'The Gardiner code is available, but the glossary has no verified information for this sign.',
        '798e5d548c0623e5.svg',
        'Back to Result',
        'Back',
      ),
      RecoveryKind.partialRecognition => (
        'RECOGNITION',
        'Some signs were not identified',
        'Detected regions are still visible. You can inspect identified signs or retry with a clearer photo.',
        'fb145c972e7bfbb9.svg',
        'View Partial Results',
        'Try Another Image',
      ),
      RecoveryKind.noSamples => (
        'ON-DEVICE EXAMPLES',
        'No sample images available',
        'You can still photograph an inscription or select a photo from your gallery.',
        '27065c78623a93e9.svg',
        'Open Camera',
        'Choose from Gallery',
      ),
      RecoveryKind.inferenceFailure => (
        'RECOGNITION',
        'Recognition could not finish',
        'Your selected image is still ready to analyze.',
        '40859a2494801756.svg',
        'Try Again',
        'Back',
      ),
    };
    return Scaffold(
      appBar: AppBar(
        title: Text(kind == RecoveryKind.noSamples ? 'Examples' : 'KEMET'),
      ),
      body: SafeArea(
        top: false,
        child: Padding(
          padding: EdgeInsets.fromLTRB(24, 0, 24, screenBottomPadding(context)),
          child: Column(
            children: [
              Expanded(
                child: LayoutBuilder(
                  builder: (context, constraints) => SingleChildScrollView(
                    child: ConstrainedBox(
                      constraints: BoxConstraints(
                        minHeight: constraints.maxHeight,
                      ),
                      child: Column(
                        mainAxisAlignment: MainAxisAlignment.center,
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Container(
                            width: 104,
                            height: 104,
                            decoration: BoxDecoration(
                              color: KemetColors.warm,
                              borderRadius: BorderRadius.circular(28),
                            ),
                            alignment: Alignment.center,
                            child: Container(
                              width: 72,
                              height: 72,
                              alignment: Alignment.center,
                              decoration: BoxDecoration(
                                border: Border.all(color: KemetColors.border),
                                borderRadius: BorderRadius.circular(20),
                              ),
                              child: glyphIcon(icon, size: 36),
                            ),
                          ),
                          const SizedBox(height: 18),
                          eyebrow(section),
                          const SizedBox(height: 14),
                          heading(title, size: 29),
                          const SizedBox(height: 16),
                          Text(
                            detail ?? message,
                            style: const TextStyle(
                              color: KemetColors.muted,
                              fontSize: 15,
                            ),
                          ),
                          if (label != null) ...[
                            const SizedBox(height: 16),
                            Container(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 10,
                                vertical: 5,
                              ),
                              decoration: BoxDecoration(
                                color: KemetColors.warm,
                                borderRadius: BorderRadius.circular(24),
                              ),
                              child: Text(
                                'Recognized sign  /  $label',
                                style: const TextStyle(
                                  fontSize: 12,
                                  color: KemetColors.nile,
                                ),
                              ),
                            ),
                          ],
                        ],
                      ),
                    ),
                  ),
                ),
              ),
              KemetButton(action, onPressed: onPrimary),
              const SizedBox(height: 8),
              KemetButton(
                secondary,
                secondary: true,
                onPressed: onSecondary ?? () => Navigator.pop(context),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
