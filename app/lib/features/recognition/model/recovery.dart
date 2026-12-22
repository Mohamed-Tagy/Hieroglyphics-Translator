enum RecoveryKind {
  noDetections,
  disconnected,
  busy,
  timeout,
  invalidImage,
  imageTooLarge,
  cameraPermission,
  galleryPermission,
  modelUnavailable,
  missingGlossary,
  partialRecognition,
  noSamples,
  inferenceFailure,
}

enum ProcessingPhase { uploading, analyzing, preparing }

class RecognitionFailure implements Exception {
  const RecognitionFailure(this.kind, this.message, {this.code});
  final RecoveryKind kind;
  final String message;
  final String? code;

  @override
  String toString() => message;
}
