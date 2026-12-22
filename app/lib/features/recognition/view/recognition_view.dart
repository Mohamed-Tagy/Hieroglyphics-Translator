import 'package:material_ui/material_ui.dart';

import '../../../core/theme/kemet_theme.dart';
import '../../../core/widgets/kemet_widgets.dart';
import '../../connection/model/server_status.dart';
import '../../results/view/results_view.dart';
import '../model/recognition.dart';
import '../model/recovery.dart';
import 'recovery_view.dart';
import '../view_model/recognition_view_model.dart';

class RecognitionView extends StatefulWidget {
  const RecognitionView({
    super.key,
    required this.model,
    required this.onRetake,
    required this.onReplace,
    required this.onSettings,
    required this.onDone,
  });
  final RecognitionViewModel model;
  final Future<bool> Function() onRetake, onReplace;
  final VoidCallback onSettings, onDone;

  @override
  State<RecognitionView> createState() => _RecognitionViewState();
}

class _RecognitionViewState extends State<RecognitionView> {
  Future<void> _analyze() async {
    final model = widget.model;
    if (!model.canAnalyze) {
      await _recover(
        model.catalog == null
            ? RecoveryKind.disconnected
            : RecoveryKind.modelUnavailable,
      );
      return;
    }
    final result = await model.analyze();
    if (!mounted) return;
    if (result == null) {
      if (model.failure case final failure?) await _recover(failure.kind);
      return;
    }
    if (result.isPage &&
        result.totalDetections == 0 &&
        result.totalErrors == 0) {
      await _recover(RecoveryKind.noDetections);
      return;
    }
    if (result.isPage &&
        (result.totalErrors > 0 ||
            result.totalClassified < result.totalDetections)) {
      final showPartial = await Navigator.push<bool>(
        context,
        MaterialPageRoute(
          builder: (recoveryContext) => RecoveryView(
            kind: RecoveryKind.partialRecognition,
            onPrimary: () => Navigator.pop(recoveryContext, true),
            onSecondary: widget.onDone,
          ),
        ),
      );
      if (!mounted || showPartial != true) return;
    }
    await Navigator.push(
      context,
      MaterialPageRoute(
        builder: (_) =>
            ResultsView(model: model, result: result, onDone: widget.onDone),
      ),
    );
  }

  Future<void> _recover(RecoveryKind kind) async {
    await Navigator.push(
      context,
      MaterialPageRoute(
        builder: (recoveryContext) => RecoveryView(
          kind: kind,
          onPrimary: () async {
            Navigator.pop(recoveryContext);
            if (!mounted) return;
            switch (kind) {
              case RecoveryKind.noDetections:
                widget.onDone();
              case RecoveryKind.disconnected || RecoveryKind.timeout:
                widget.onSettings();
              case RecoveryKind.invalidImage || RecoveryKind.imageTooLarge:
                await widget.onReplace();
              case RecoveryKind.modelUnavailable:
                await Navigator.push(
                  context,
                  MaterialPageRoute(
                    builder: (_) => ModelSelectionView(model: widget.model),
                  ),
                );
              default:
                await _analyze();
            }
          },
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: widget.model,
    builder: (context, _) {
      final model = widget.model;
      if (model.busy) return ProcessingView(model: model);
      final image = model.image;
      return Scaffold(
        appBar: AppBar(title: const Text('Review Image')),
        body: ScreenBody(
          actions: [
            KemetButton(
              model.error == null ? 'Analyze Image' : 'Retry Analysis',
              onPressed: image != null ? _analyze : null,
            ),
          ],
          children: [
            const SizedBox(height: 8),
            if (image != null)
              ClipRRect(
                borderRadius: BorderRadius.circular(24),
                child: SizedBox(
                  height: 276,
                  child: Stack(
                    fit: StackFit.expand,
                    children: [
                      Image.memory(image.bytes, fit: BoxFit.cover),
                      Positioned(
                        left: 14,
                        bottom: 14,
                        child: Container(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 11,
                            vertical: 7,
                          ),
                          decoration: BoxDecoration(
                            color: Colors.white.withValues(alpha: .86),
                            borderRadius: BorderRadius.circular(20),
                          ),
                          child: Text(
                            'SOURCE  /  ${image.source}',
                            style: const TextStyle(fontSize: 11),
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            const SizedBox(height: 12),
            Row(
              children: [
                Expanded(
                  child: KemetButton(
                    'Retake',
                    secondary: true,
                    onPressed: () => widget.onRetake(),
                  ),
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: KemetButton(
                    'Replace Image',
                    secondary: true,
                    onPressed: () => widget.onReplace(),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),
            eyebrow('Recognition mode'),
            const SizedBox(height: 12),
            ModeControl(mode: model.mode, onChanged: model.setMode),
            const SizedBox(height: 12),
            GestureDetector(
              onTap: () => Navigator.push(
                context,
                MaterialPageRoute(
                  builder: (_) => ModelSelectionView(model: model),
                ),
              ),
              child: Container(
                padding: const EdgeInsets.all(14),
                decoration: BoxDecoration(
                  color: Colors.white,
                  borderRadius: BorderRadius.circular(16),
                ),
                child: Row(
                  children: [
                    glyphIcon('fc17c755dbba1178.svg'),
                    const SizedBox(width: 12),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          heading(
                            model.classifier == null
                                ? 'Choose a model'
                                : modelName(model.classifier!),
                            size: 17,
                          ),
                          caption(
                            [
                              if (model.classifier != null)
                                modelDescription(model.classifier!)
                                    .split(' · ')
                                    .first,
                              if (model.mode == RecognitionMode.page &&
                                  model.detector != null)
                                modelName(model.detector!),
                            ].join(' · '),
                          ),
                        ],
                      ),
                    ),
                    glyphIcon('07315904ee23d6f4.svg'),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 12),
            caption(
              'Your photo is sent to the recognition server on your local network.',
            ),
            if (model.availabilityReason case final reason?) ...[
              const SizedBox(height: 10),
              Text(
                reason,
                style: const TextStyle(color: KemetColors.red, fontSize: 12),
              ),
            ],
            if (model.catalog == null) ...[
              const SizedBox(height: 12),
              KemetButton(
                'Connect to Server',
                secondary: true,
                onPressed: widget.onSettings,
              ),
            ],
            if (model.error case final error?) ...[
              const SizedBox(height: 12),
              Text(error, style: const TextStyle(color: KemetColors.red)),
            ],
          ],
        ),
      );
    },
  );
}

class ModelSelectionView extends StatefulWidget {
  const ModelSelectionView({super.key, required this.model});
  final RecognitionViewModel model;
  @override
  State<ModelSelectionView> createState() => _ModelSelectionViewState();
}

class _ModelSelectionViewState extends State<ModelSelectionView> {
  late String? classifier = widget.model.classifier;
  late String? detector = widget.model.detector;

  @override
  Widget build(BuildContext context) {
    final model = widget.model;
    final catalog = model.catalog;
    final canApply =
        (catalog?.classifiers.any(
              (option) => option.id == classifier && option.available,
            ) ??
            false) &&
        (model.mode == RecognitionMode.crop ||
            (catalog?.detectors.any(
                  (option) => option.id == detector && option.available,
                ) ??
                false));
    return Scaffold(
      appBar: AppBar(title: const Text('Recognition Settings')),
      body: ScreenBody(
        actions: [
          KemetButton(
            'Apply Settings',
            onPressed: !canApply
                ? null
                : () {
                    model.selectModels(classifier, detector);
                    Navigator.pop(context);
                  },
          ),
        ],
        children: [
          eyebrow(model.mode.label),
          const SizedBox(height: 12),
          heading('Recognition Model'),
          const SizedBox(height: 12),
          for (final id in ['hog-svm', 'dino-ft'])
            _option(
              id,
              catalog?.classifiers,
              classifier,
              (id) => setState(() => classifier = id),
            ),
          if (model.mode == RecognitionMode.page) ...[
            const SizedBox(height: 4),
            heading('Detection Method'),
            const SizedBox(height: 12),
            for (final id in ['contour', 'yolo'])
              _option(
                id,
                catalog?.detectors,
                detector,
                (id) => setState(() => detector = id),
              ),
          ],
          if (catalog == null)
            caption(
              'Connect to the server to check which models are available.',
            ),
          if (model.mode == RecognitionMode.page)
            ListTile(
              contentPadding: EdgeInsets.zero,
              title: caption('Advanced settings'),
              trailing: glyphIcon('07315904ee23d6f4.svg'),
              onTap: () => showModalBottomSheet<void>(
                context: context,
                builder: (_) => SafeArea(
                  child: Padding(
                    padding: const EdgeInsets.all(24),
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        heading('Advanced settings'),
                        const SizedBox(height: 12),
                        const Text(
                          'Detection uses the server’s configured confidence threshold.',
                        ),
                        if (catalog != null)
                          for (final option in catalog.detectors)
                            if (option.defaultThreshold != null)
                              Padding(
                                padding: const EdgeInsets.only(top: 10),
                                child: Text(
                                  '${modelName(option.id)}: ${option.defaultThreshold}',
                                ),
                              ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
        ],
      ),
    );
  }

  Widget _option(
    String id,
    List<ModelOption>? options,
    String? selected,
    ValueChanged<String> change,
  ) {
    final option = options?.where((item) => item.id == id).firstOrNull;
    final available = option?.available == true;
    final active = selected == id;
    final detail = available
        ? modelDescription(id)
        : option?.reason ?? 'Connect to check availability';
    return Padding(
      padding: const EdgeInsets.only(bottom: 12),
      child: InkWell(
        onTap: available ? () => change(id) : null,
        borderRadius: BorderRadius.circular(16),
        child: Container(
          padding: const EdgeInsets.all(14),
          decoration: BoxDecoration(
            color: active ? const Color(0xFFEFF4F0) : Colors.white,
            borderRadius: BorderRadius.circular(16),
            border: Border.all(
              color: active ? KemetColors.nile : KemetColors.border,
            ),
          ),
          child: Row(
            children: [
              Container(
                width: 18,
                height: 18,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  border: Border.all(
                    color: active ? KemetColors.nile : KemetColors.muted,
                    width: active ? 5 : 1,
                  ),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    heading(
                      modelName(id),
                      size: 17,
                      color: available ? KemetColors.ink : KemetColors.muted,
                    ),
                    if (detail.isNotEmpty) caption(detail),
                  ],
                ),
              ),
              if (!available)
                const Icon(
                  Icons.lock_outline,
                  size: 16,
                  color: KemetColors.muted,
                ),
            ],
          ),
        ),
      ),
    );
  }
}

class ProcessingView extends StatelessWidget {
  const ProcessingView({super.key, required this.model});
  final RecognitionViewModel model;

  @override
  Widget build(BuildContext context) {
    final (title, description) = switch (model.phase) {
      ProcessingPhase.uploading => (
        'Uploading your image',
        'Sending the image over your local network.',
      ),
      ProcessingPhase.analyzing => (
        'Analyzing your image',
        'Identifying individual hieroglyphic signs.',
      ),
      ProcessingPhase.preparing => (
        'Preparing the result',
        'Getting your recognition result ready to view.',
      ),
    };
    return PopScope(
      canPop: false,
      child: Scaffold(
        backgroundColor: KemetColors.camera,
        body: SafeArea(
          child: Padding(
            padding: EdgeInsets.fromLTRB(
              24,
              12,
              24,
              screenBottomPadding(context),
            ),
            child: Column(
              children: [
                Row(
                  children: [
                    glyphIcon(KemetAssets.onboardingLogo, size: 32),
                    const SizedBox(width: 10),
                    const Expanded(
                      child: Text(
                        'KEMET  /  RECOGNITION',
                        style: TextStyle(
                          color: Color(0xFFE3D4B9),
                          fontSize: 11,
                          letterSpacing: 1.5,
                        ),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                Expanded(
                  child: Center(
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Flexible(
                          child: ConstrainedBox(
                            constraints: const BoxConstraints(maxHeight: 336),
                            child: ClipRRect(
                              borderRadius: BorderRadius.circular(24),
                              child: SizedBox(
                                width: double.infinity,
                                height: 336,
                                child: Opacity(
                                  opacity: .82,
                                  child: Image.memory(
                                    model.image!.bytes,
                                    fit: BoxFit.cover,
                                  ),
                                ),
                              ),
                            ),
                          ),
                        ),
                        const SizedBox(height: 14),
                        const SizedBox(
                          width: 24,
                          height: 24,
                          child: CircularProgressIndicator(
                            strokeWidth: 2.5,
                            color: Color(0xFFE3D4B9),
                          ),
                        ),
                        const SizedBox(height: 14),
                        heading(title, color: Colors.white),
                        const SizedBox(height: 8),
                        Text(
                          description,
                          textAlign: TextAlign.center,
                          style: const TextStyle(
                            color: Colors.white70,
                            fontSize: 12,
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
                const SizedBox(height: 12),
                KemetButton('Cancel', secondary: true, onPressed: model.cancel),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
