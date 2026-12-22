import 'dart:typed_data';

enum RecognitionMode { page, crop }

extension RecognitionModeLabel on RecognitionMode {
  String get label =>
      this == RecognitionMode.page ? 'Full Inscription' : 'Single Glyph';
}

String modelName(String id) => switch (id) {
  'hog-svm' => 'Classical Vision',
  'dino-ft' => 'AI Vision',
  'contour' => 'Classical Contours',
  'yolo' => 'YOLO Detection',
  _ => id,
};

String modelDescription(String id) => switch (id) {
  'hog-svm' => 'HOG + SVM · Handcrafted shape and edge features',
  'dino-ft' => 'DINOv2 Transformer · Fine-tuned vision transformer',
  _ => '',
};

class RecognitionImage {
  const RecognitionImage(this.bytes, {this.source = 'Camera / Gallery'});
  final Uint8List bytes;
  final String source;
}

class ImageSize {
  const ImageSize(this.width, this.height);
  final int width;
  final int height;

  factory ImageSize.fromJson(Map<String, dynamic> json) =>
      ImageSize(json['width'] as int, json['height'] as int);
}

class SignBox {
  const SignBox(this.x, this.y, this.width, this.height);
  final double x, y, width, height;

  factory SignBox.fromJson(List<dynamic> json) {
    final values = json.map((n) => (n as num).toDouble()).toList();
    return SignBox(values[0], values[1], values[2], values[3]);
  }
}

class GlossaryEntry {
  const GlossaryEntry(
    this.label,
    this.codepoint,
    this.description,
    this.function,
    this.sound,
    this.source,
  );
  final String label, codepoint, description, function, sound, source;

  factory GlossaryEntry.fromJson(Map<String, dynamic> json) => GlossaryEntry(
    json['label'] as String,
    json['codepoint'] as String,
    json['description'] as String,
    json['function'] as String,
    json['sound'] as String,
    json['source'] as String,
  );

  static GlossaryEntry? parse(Object? value) => value == null
      ? null
      : GlossaryEntry.fromJson(value as Map<String, dynamic>);
}

class Detection {
  const Detection({
    required this.id,
    required this.box,
    this.clippedBox,
    required this.detectionScore,
    this.label,
    this.classifierScore,
    required this.status,
    this.reason,
    this.glossary,
  });
  final String id, status;
  final SignBox box;
  final SignBox? clippedBox;
  final String? label, reason;
  final double detectionScore;
  final double? classifierScore;
  final GlossaryEntry? glossary;

  factory Detection.fromJson(Map<String, dynamic> json) => Detection(
    id: json['id'] as String,
    box: SignBox.fromJson(json['bbox_xywh'] as List),
    clippedBox: json['clipped_bbox_xywh'] == null
        ? null
        : SignBox.fromJson(json['clipped_bbox_xywh'] as List),
    detectionScore: (json['detection_confidence'] as num).toDouble(),
    label: json['predicted_label'] as String?,
    classifierScore: (json['classifier_score'] as num?)?.toDouble(),
    status: json['status'] as String,
    reason: json['reason'] as String?,
    glossary: GlossaryEntry.parse(json['glossary']),
  );
}

class RecognitionResult {
  const RecognitionResult({
    required this.imageSize,
    required this.classifier,
    required this.latencyMs,
    required this.disclaimer,
    this.detector,
    this.threshold,
    this.detections = const [],
    this.totalDetections = 0,
    this.totalClassified = 0,
    this.totalErrors = 0,
    this.rejectedCount = 0,
    this.label,
    this.score,
    this.glossary,
    this.top5,
  });
  final ImageSize imageSize;
  final String classifier, disclaimer;
  final double latencyMs;
  final String? detector, label;
  final double? threshold, score;
  final List<Detection> detections;
  final int totalDetections, totalClassified, totalErrors, rejectedCount;
  final GlossaryEntry? glossary;
  final List<String>? top5;

  bool get isPage => detector != null;

  factory RecognitionResult.fromJson(Map<String, dynamic> json) =>
      RecognitionResult(
        imageSize: ImageSize.fromJson(
          json['image_size'] as Map<String, dynamic>,
        ),
        classifier: json['classifier'] as String,
        latencyMs: (json['latency_ms'] as num).toDouble(),
        disclaimer: json['disclaimer'] as String,
        detector: json['detector'] as String?,
        threshold: (json['conf_threshold'] as num?)?.toDouble(),
        detections: (json['detections'] as List? ?? const [])
            .map((row) => Detection.fromJson(row as Map<String, dynamic>))
            .toList(),
        totalDetections: json['total_detections'] as int? ?? 0,
        totalClassified: json['total_classified'] as int? ?? 0,
        totalErrors: json['total_errors'] as int? ?? 0,
        rejectedCount: json['rejected_count'] as int? ?? 0,
        label: json['predicted_label'] as String?,
        score: (json['classifier_score'] as num?)?.toDouble(),
        glossary: GlossaryEntry.parse(json['glossary']),
        top5: (json['top5'] as List?)?.cast<String>(),
      );
}
