import 'dart:math' as math;

import 'package:dio/dio.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/theme/kemet_theme.dart';
import '../../../core/widgets/kemet_widgets.dart';
import '../../recognition/model/recognition.dart';
import '../../recognition/model/recovery.dart';
import '../../recognition/view_model/recognition_view_model.dart';

Rect signRect(Detection row, ImageSize size) {
  final box = row.clippedBox ?? row.box;
  return Rect.fromLTWH(box.x, box.y, box.width, box.height).intersect(
    Rect.fromLTWH(0, 0, size.width.toDouble(), size.height.toDouble()),
  );
}

class SignThumbnail extends StatelessWidget {
  const SignThumbnail({
    super.key,
    required this.image,
    required this.size,
    required this.row,
  });
  final RecognitionImage image;
  final ImageSize size;
  final Detection row;

  @override
  Widget build(BuildContext context) {
    final rect = signRect(row, size);
    if (rect.isEmpty) {
      return const ColoredBox(
        color: KemetColors.control,
        child: Center(child: Icon(Icons.image_not_supported_outlined)),
      );
    }
    return ClipRRect(
      borderRadius: BorderRadius.circular(8),
      child: LayoutBuilder(
        builder: (context, constraints) {
          final scale = math.max(
            constraints.maxWidth / rect.width,
            constraints.maxHeight / rect.height,
          );
          return ClipRect(
            child: Stack(
              clipBehavior: Clip.hardEdge,
              children: [
                Positioned(
                  left:
                      -rect.left * scale +
                      (constraints.maxWidth - rect.width * scale) / 2,
                  top:
                      -rect.top * scale +
                      (constraints.maxHeight - rect.height * scale) / 2,
                  width: size.width * scale,
                  height: size.height * scale,
                  child: Image.memory(
                    image.bytes,
                    fit: BoxFit.fill,
                    gaplessPlayback: true,
                  ),
                ),
              ],
            ),
          );
        },
      ),
    );
  }
}

class ResultImage extends StatelessWidget {
  const ResultImage({
    super.key,
    required this.image,
    required this.result,
    required this.showBoxes,
    required this.onSelect,
    this.transformationController,
  });
  final RecognitionImage image;
  final RecognitionResult result;
  final bool showBoxes;
  final ValueChanged<Detection> onSelect;
  final TransformationController? transformationController;

  @override
  Widget build(BuildContext context) => ClipRRect(
    borderRadius: BorderRadius.circular(24),
    child: SizedBox(
      height: 244,
      child: ColoredBox(
        color: KemetColors.control,
        child: LayoutBuilder(
          builder: (context, constraints) {
            final size = result.imageSize;
            final scale = math.min(
              constraints.maxWidth / size.width,
              constraints.maxHeight / size.height,
            );
            final width = size.width * scale, height = size.height * scale;
            final offset = Offset(
              (constraints.maxWidth - width) / 2,
              (constraints.maxHeight - height) / 2,
            );
            return InteractiveViewer(
              transformationController: transformationController,
              minScale: 1,
              maxScale: 5,
              child: Stack(
                children: [
                  Positioned(
                    left: offset.dx,
                    top: offset.dy,
                    width: width,
                    height: height,
                    child: Image.memory(image.bytes, fit: BoxFit.fill),
                  ),
                  if (showBoxes)
                    for (final row in result.detections)
                      if (!signRect(row, size).isEmpty)
                        _box(row, size, scale, offset),
                ],
              ),
            );
          },
        ),
      ),
    ),
  );

  Widget _box(Detection row, ImageSize size, double scale, Offset offset) {
    final rect = signRect(row, size);
    return Positioned(
      left: offset.dx + rect.left * scale,
      top: offset.dy + rect.top * scale,
      width: rect.width * scale,
      height: rect.height * scale,
      child: GestureDetector(
        onTap: () => onSelect(row),
        behavior: HitTestBehavior.opaque,
        child: DecoratedBox(
          decoration: BoxDecoration(
            border: Border.all(
              color: row.status == 'ok'
                  ? const Color(0xFFE7D4B5)
                  : Colors.white70,
              width: 1.5,
            ),
            borderRadius: BorderRadius.circular(4),
            color: Colors.white.withValues(alpha: .07),
          ),
        ),
      ),
    );
  }
}

class ResultsView extends StatelessWidget {
  const ResultsView({
    super.key,
    required this.model,
    required this.result,
    required this.onDone,
  });
  final RecognitionViewModel model;
  final RecognitionResult result;
  final VoidCallback onDone;

  @override
  Widget build(BuildContext context) {
    final image = model.image!;
    return Scaffold(
      appBar: AppBar(
        title: Text(result.isPage ? 'Recognition Results' : 'Glyph Result'),
        actions: result.isPage
            ? [
                IconButton(
                  tooltip: 'Toggle bounding boxes',
                  icon: glyphIcon('8a033ed8cb79ab90.svg'),
                  onPressed: () => model.setBoxesVisible(!model.boxesVisible),
                ),
              ]
            : null,
      ),
      body: ListenableBuilder(
        listenable: model,
        builder: (context, _) => ScreenBody(
          actions: [
            if (!result.isPage)
              KemetButton(
                'Compare Models',
                secondary: true,
                onPressed: () => Navigator.push(
                  context,
                  MaterialPageRoute(
                    builder: (_) => ComparisonView(model: model),
                  ),
                ),
              ),
            KemetButton('Scan Another Image', onPressed: onDone),
          ],
          children: [
            eyebrow(
              result.isPage
                  ? 'Full Inscription  /  Recognition result'
                  : 'Single Glyph  /  Recognition result',
            ),
            const SizedBox(height: 8),
            if (result.isPage) ...[
              ResultImage(
                image: image,
                result: result,
                showBoxes: model.boxesVisible,
                onSelect: (row) => _showDetail(context, image, row),
              ),
              const SizedBox(height: 8),
              Row(
                children: [
                  Expanded(child: caption('Pinch to zoom · Drag to pan')),
                  GestureDetector(
                    onTap: () => model.setBoxesVisible(!model.boxesVisible),
                    child: Text(
                      model.boxesVisible ? 'Boxes visible' : 'Boxes hidden',
                      style: const TextStyle(
                        color: KemetColors.nile,
                        fontSize: 12,
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 10),
              Container(
                padding: const EdgeInsets.all(14),
                decoration: BoxDecoration(
                  color: KemetColors.warm,
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Row(
                  children: [
                    glyphIcon('13775667e5c41612.svg'),
                    const SizedBox(width: 12),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          heading(
                            '${result.totalDetections} detected · ${result.totalClassified} identified',
                            size: 17,
                          ),
                          caption(
                            '${modelName(result.classifier)} · ${modelName(result.detector!)} · ${result.latencyMs.round()} ms',
                          ),
                          if (result.totalErrors > 0)
                            caption(
                              '${result.totalErrors} failed · ${result.rejectedCount} rejected',
                            ),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 12),
              heading('Detected signs'),
              const SizedBox(height: 8),
              if (result.detections.isNotEmpty)
                SizedBox(
                  height:
                      65 +
                      MediaQuery.textScalerOf(context).scale(17) * 1.2 +
                      MediaQuery.textScalerOf(context).scale(12) *
                          (result.detections.any(
                                (row) => row.classifierScore == null,
                              )
                              ? 2.8
                              : 1.6),
                  child: ListView.separated(
                    scrollDirection: Axis.horizontal,
                    itemCount: result.detections.length,
                    separatorBuilder: (_, _) => const SizedBox(width: 8),
                    itemBuilder: (context, index) {
                      final row = result.detections[index];
                      return InkWell(
                        onTap: () => _showDetail(context, image, row),
                        child: Container(
                          width: 108,
                          padding: const EdgeInsets.all(6),
                          decoration: BoxDecoration(
                            color: KemetColors.warm,
                            borderRadius: BorderRadius.circular(13),
                          ),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              SizedBox(
                                height: 49,
                                width: double.infinity,
                                child: SignThumbnail(
                                  image: image,
                                  size: result.imageSize,
                                  row: row,
                                ),
                              ),
                              const SizedBox(height: 4),
                              heading(row.label ?? '—', size: 17),
                              caption(
                                row.classifierScore?.toStringAsFixed(2) ??
                                    'Unidentified',
                              ),
                            ],
                          ),
                        ),
                      );
                    },
                  ),
                ),
            ] else ...[
              ClipRRect(
                borderRadius: BorderRadius.circular(24),
                child: Image.memory(
                  image.bytes,
                  height: 211,
                  width: double.infinity,
                  fit: BoxFit.cover,
                ),
              ),
              const SizedBox(height: 10),
              eyebrow('Gardiner code'),
              heading(result.label ?? '—', size: 38),
              const SizedBox(height: 10),
              ScoreIndicator('Classification score', result.score),
              const SizedBox(height: 20),
              MetadataRow(
                modelName(result.classifier),
                '${result.latencyMs.round()} ms',
              ),
              const Divider(),
              GlyphMetadata(glossary: result.glossary),
              if (result.top5 case final alternatives?
                  when alternatives.isNotEmpty) ...[
                const SizedBox(height: 12),
                caption('Ranked labels'),
                Text(alternatives.join(' · ')),
              ],
            ],
            const SizedBox(height: 8),
            caption(result.disclaimer),
          ],
        ),
      ),
    );
  }

  void _showDetail(
    BuildContext context,
    RecognitionImage image,
    Detection row,
  ) {
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: KemetColors.background,
      showDragHandle: true,
      builder: (context) => SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.fromLTRB(24, 0, 24, 26),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  SizedBox(
                    width: 76,
                    height: 92,
                    child: SignThumbnail(
                      image: image,
                      size: result.imageSize,
                      row: row,
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        eyebrow('Gardiner code'),
                        heading(row.label ?? '—', size: 38),
                      ],
                    ),
                  ),
                  IconButton(
                    onPressed: () => Navigator.pop(context),
                    icon: glyphIcon('005efbb61312cb6f.svg'),
                    style: IconButton.styleFrom(
                      backgroundColor: KemetColors.control,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 12),
              ScoreIndicator('Classification score', row.classifierScore),
              const SizedBox(height: 20),
              MetadataRow(
                'Detection confidence',
                row.detectionScore.toStringAsFixed(2),
              ),
              const Divider(),
              GlyphMetadata(glossary: row.glossary),
              if (row.status != 'ok') caption(row.reason ?? row.status),
              const SizedBox(height: 12),
              Container(
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: KemetColors.warm,
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Row(
                  children: [
                    glyphIcon('ee83fa135e5329c4.svg'),
                    const SizedBox(width: 8),
                    const Expanded(
                      child: Text(
                        'Descriptions are sourced from Unicode Unikemet when available.',
                        style: TextStyle(color: KemetColors.nile, fontSize: 12),
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class ScoreIndicator extends StatelessWidget {
  const ScoreIndicator(this.title, this.score, {super.key});
  final String title;
  final double? score;

  @override
  Widget build(BuildContext context) => Column(
    children: [
      MetadataRow(title, score?.toStringAsFixed(2) ?? 'Unavailable'),
      const SizedBox(height: 6),
      ClipRRect(
        borderRadius: BorderRadius.circular(4),
        child: LinearProgressIndicator(
          value: score ?? 0,
          minHeight: 5,
          color: KemetColors.nile,
          backgroundColor: KemetColors.control,
        ),
      ),
    ],
  );
}

class MetadataRow extends StatelessWidget {
  const MetadataRow(this.label, this.value, {super.key});
  final String label, value;
  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.symmetric(vertical: 3),
    child: Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Expanded(
          child: Text(
            label,
            style: const TextStyle(color: KemetColors.muted, fontSize: 14),
          ),
        ),
        const SizedBox(width: 8),
        Flexible(
          child: Text(value.isEmpty ? '—' : value, textAlign: TextAlign.right),
        ),
      ],
    ),
  );
}

class GlyphMetadata extends StatelessWidget {
  const GlyphMetadata({super.key, required this.glossary});
  final GlossaryEntry? glossary;
  @override
  Widget build(BuildContext context) {
    final entry = glossary;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        heading(
          entry == null || entry.description.isEmpty
              ? 'No description available'
              : entry.description,
          size: 21,
        ),
        if (entry != null) ...[
          MetadataRow('Function', entry.function),
          MetadataRow('Sound', entry.sound),
          MetadataRow('Unicode', entry.codepoint),
          caption(
            'Source: ${entry.source.isEmpty ? 'Unavailable' : entry.source}',
          ),
        ],
      ],
    );
  }
}

class ComparisonView extends StatefulWidget {
  const ComparisonView({super.key, required this.model});
  final RecognitionViewModel model;
  @override
  State<ComparisonView> createState() => _ComparisonViewState();
}

class _ComparisonViewState extends State<ComparisonView> {
  final _results = <String, RecognitionResult>{};
  final _errors = <String, RecognitionFailure>{};
  final _token = CancelToken();
  bool _busy = true;

  @override
  void initState() {
    super.initState();
    _compare();
  }

  Future<void> _compare() async {
    for (final id in ['hog-svm', 'dino-ft']) {
      if (!mounted || _token.isCancelled) return;
      final option = widget.model.catalog?.classifiers
          .where((item) => item.id == id)
          .firstOrNull;
      if (option?.available != true) {
        setState(
          () => _errors[id] = RecognitionFailure(
            RecoveryKind.modelUnavailable,
            option?.reason ?? 'Model unavailable',
          ),
        );
        continue;
      }
      try {
        final result = await widget.model.compare(id, _token);
        if (mounted && !_token.isCancelled) {
          setState(() => _results[id] = result);
        }
      } catch (error) {
        if (mounted && !_token.isCancelled) {
          setState(
            () => _errors[id] = RecognitionViewModel.classifyFailure(error),
          );
        }
      }
    }
    if (mounted && !_token.isCancelled) setState(() => _busy = false);
  }

  @override
  void dispose() {
    _token.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text('Compare Models')),
    body: ScreenBody(
      actions: [
        KemetButton(
          'Back to Result',
          secondary: true,
          onPressed: () => Navigator.pop(context),
        ),
      ],
      children: [
        Row(
          children: [
            ClipRRect(
              borderRadius: BorderRadius.circular(16),
              child: Image.memory(
                widget.model.image!.bytes,
                width: 94,
                height: 110,
                fit: BoxFit.cover,
              ),
            ),
            const SizedBox(width: 14),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  eyebrow('Same input'),
                  const SizedBox(height: 8),
                  heading('Compare Models'),
                  caption(
                    'See how different recognition methods identify the same sign.',
                  ),
                ],
              ),
            ),
          ],
        ),
        const SizedBox(height: 12),
        for (final id in ['hog-svm', 'dino-ft']) ...[
          Container(
            padding: const EdgeInsets.all(16),
            decoration: BoxDecoration(
              color: Colors.white,
              border: Border.all(color: KemetColors.border),
              borderRadius: BorderRadius.circular(20),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                heading(modelName(id), size: 18),
                caption(modelDescription(id).split(' · ').first),
                const Divider(),
                if (_results[id] case final result?)
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      _metric('Gardiner code', result.label ?? '—'),
                      _metric(
                        'Class. score',
                        result.score?.toStringAsFixed(2) ?? '—',
                      ),
                      _metric('Latency', '${result.latencyMs.round()} ms'),
                    ],
                  )
                else if (_errors[id] case final error?)
                  Text(error.message)
                else
                  const LinearProgressIndicator(),
              ],
            ),
          ),
          const SizedBox(height: 10),
        ],
        if (!_busy && _results.length == 2)
          Container(
            padding: const EdgeInsets.all(12),
            decoration: BoxDecoration(
              color: KemetColors.warm,
              borderRadius: BorderRadius.circular(12),
            ),
            child: Text(
              _results.values.first.label == _results.values.last.label
                  ? 'Both models identified the same sign.'
                  : 'The models returned different signs.',
              style: const TextStyle(color: KemetColors.nile, fontSize: 12),
            ),
          ),
        const SizedBox(height: 10),
        caption(
          'Scores describe each model’s output. They do not establish which model is more accurate.',
        ),
      ],
    ),
  );

  Widget _metric(String label, String value) => Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      caption(label),
      const SizedBox(height: 4),
      heading(value, size: 17),
    ],
  );
}
