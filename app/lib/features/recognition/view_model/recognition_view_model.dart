import 'package:dio/dio.dart';
import 'package:flutter/foundation.dart';
import 'package:image/image.dart' as img;

import '../../../core/network/api_client.dart';
import '../../connection/model/server_status.dart';
import '../model/recognition.dart';
import '../model/recovery.dart';

Uint8List normalizeImage(Uint8List bytes) {
  final decoded = img.decodeImage(bytes);
  if (decoded == null) {
    throw const RecognitionFailure(
      RecoveryKind.invalidImage,
      'Choose a JPEG or PNG image.',
    );
  }
  final oriented = img.bakeOrientation(decoded);
  if (oriented.width * oriented.height > 16000000) {
    throw const RecognitionFailure(
      RecoveryKind.imageTooLarge,
      'Choose an image smaller than 16 megapixels.',
    );
  }
  final result = img.encodeJpg(oriented, quality: 92);
  if (result.length > 10 * 1024 * 1024) {
    throw const RecognitionFailure(
      RecoveryKind.imageTooLarge,
      'Choose an image under 10 MiB.',
    );
  }
  return result;
}

class RecognitionViewModel extends ChangeNotifier {
  RecognitionViewModel(this._api, {this.refreshCapabilities});
  final Future<void> Function()? refreshCapabilities;
  final ApiClient _api;
  RecognitionMode mode = RecognitionMode.page;
  String? classifier;
  String? detector;
  ModelCatalog? catalog;
  RecognitionImage? image;
  RecognitionResult? result;
  bool boxesVisible = true;
  bool busy = false;
  String? error;
  RecognitionFailure? failure;
  ProcessingPhase phase = ProcessingPhase.uploading;
  CancelToken? _request;
  bool _disposed = false;

  void updateCatalog(ModelCatalog? value) {
    catalog = value;
    if (value != null) {
      classifier ??= _preferred(value.classifiers, 'dino-ft');
      detector ??= _preferred(value.detectors, 'yolo');
    }
    notifyListeners();
  }

  String? _preferred(List<ModelOption> options, String preferred) {
    final available = options.where((option) => option.available).toList();
    if (available.any((option) => option.id == preferred)) return preferred;
    return available.firstOrNull?.id;
  }

  String? get availabilityReason {
    if (catalog == null) return 'Connect to the recognition server.';
    if (!(catalog!.classifiers.any(
      (option) => option.id == classifier && option.available,
    ))) {
      return catalog!.classifiers
              .where((option) => option.id == classifier)
              .firstOrNull
              ?.reason ??
          'Choose an available recognition model.';
    }
    if (mode == RecognitionMode.page &&
        !catalog!.detectors.any(
          (option) => option.id == detector && option.available,
        )) {
      return catalog!.detectors
              .where((option) => option.id == detector)
              .firstOrNull
              ?.reason ??
          'Choose an available detection method.';
    }
    return null;
  }

  bool get canAnalyze =>
      !busy &&
      image != null &&
      (catalog?.classifiers.any((o) => o.id == classifier && o.available) ??
          false) &&
      (mode == RecognitionMode.crop ||
          (catalog?.detectors.any((o) => o.id == detector && o.available) ??
              false));

  void setMode(RecognitionMode value) {
    mode = value;
    notifyListeners();
  }

  void selectModels(String? newClassifier, String? newDetector) {
    classifier = newClassifier;
    detector = newDetector;
    notifyListeners();
  }

  void setBoxesVisible(bool value) {
    boxesVisible = value;
    notifyListeners();
  }

  Future<bool> setImage(Uint8List bytes, String source) async {
    try {
      final normalized = await compute(normalizeImage, bytes);
      if (_disposed) return false;
      image = RecognitionImage(normalized, source: source);
      result = null;
      error = null;
      failure = null;
      notifyListeners();
      return true;
    } catch (exception) {
      if (!_disposed) {
        failure = exception is RecognitionFailure
            ? exception
            : const RecognitionFailure(
                RecoveryKind.invalidImage,
                'This image could not be opened.',
              );
        error = failure!.message;
        notifyListeners();
      }
      return false;
    }
  }

  Future<RecognitionResult?> analyze() async {
    if (busy || _disposed) return null;
    if (!canAnalyze) {
      failure = RecognitionFailure(
        catalog == null
            ? RecoveryKind.disconnected
            : RecoveryKind.modelUnavailable,
        'Connect to the server and select available recognition models.',
      );
      error = failure!.message;
      notifyListeners();
      return null;
    }
    final token = CancelToken();
    _request = token;
    busy = true;
    phase = ProcessingPhase.uploading;
    error = null;
    failure = null;
    result = null;
    notifyListeners();
    try {
      final value = await _api.predict(
        image: image!,
        mode: mode,
        classifier: classifier!,
        detector: detector,
        cancelToken: token,
        onSendProgress: (sent, total) {
          if (_request == token && !_disposed && total > 0 && sent >= total) {
            phase = ProcessingPhase.analyzing;
            notifyListeners();
          }
        },
        onReceiveProgress: (received, total) {
          if (_request == token &&
              !_disposed &&
              received > 0 &&
              phase != ProcessingPhase.preparing) {
            phase = ProcessingPhase.preparing;
            notifyListeners();
          }
        },
      );
      if (_request != token || _disposed) return null;
      result = value;
      return value;
    } catch (exception) {
      if (_request == token && !token.isCancelled) {
        failure = classifyFailure(exception);
        error = failure!.message;
        await _refreshUnavailable(failure!, token);
      }
      return null;
    } finally {
      if (_request == token) {
        _request = null;
        busy = false;
        if (!_disposed) notifyListeners();
      }
    }
  }

  Future<void> _refreshUnavailable(
    RecognitionFailure requestFailure,
    CancelToken token,
  ) async {
    if (_disposed ||
        token.isCancelled ||
        requestFailure.kind != RecoveryKind.modelUnavailable) {
      return;
    }
    final refresh = refreshCapabilities;
    if (refresh == null) {
      updateCatalog(null);
      return;
    }
    try {
      await refresh();
    } catch (_) {
      if (!_disposed && !token.isCancelled) updateCatalog(null);
    }
  }

  Future<RecognitionResult> compare(String id, CancelToken token) async {
    if (token.isCancelled) throw token.cancelError!;
    final input = image;
    if (_disposed || input == null) {
      throw const RecognitionFailure(
        RecoveryKind.invalidImage,
        'No image available to compare.',
      );
    }
    final option = catalog?.classifiers
        .where((option) => option.id == id)
        .firstOrNull;
    if (option?.available != true) {
      throw RecognitionFailure(
        RecoveryKind.modelUnavailable,
        option?.reason ?? 'Model unavailable',
      );
    }
    try {
      final compared = await _api.predict(
        image: input,
        mode: RecognitionMode.crop,
        classifier: id,
        cancelToken: token,
      );
      if (token.isCancelled) throw token.cancelError!;
      return compared;
    } catch (exception) {
      if (token.isCancelled) throw token.cancelError!;
      final comparisonFailure = classifyFailure(exception);
      await _refreshUnavailable(comparisonFailure, token);
      if (token.isCancelled) throw token.cancelError!;
      throw comparisonFailure;
    }
  }

  void cancel() {
    _request?.cancel();
    _request = null;
    busy = false;
    failure = null;
    error = null;
    if (!_disposed) notifyListeners();
  }

  static String errorMessage(Object exception) =>
      classifyFailure(exception).message;

  static RecognitionFailure classifyFailure(Object exception) {
    if (exception is RecognitionFailure) return exception;
    if (exception is DioException) {
      final data = exception.response?.data;
      final details = data is Map && data['error'] is Map
          ? data['error'] as Map
          : null;
      final code = details?['code'];
      final detailMessage = details?['message'];
      final message = detailMessage is String ? detailMessage : null;
      final status = exception.response?.statusCode;
      final kind = switch (code) {
        'invalid_image' || 'unsupported_format' => RecoveryKind.invalidImage,
        'image_too_large' => RecoveryKind.imageTooLarge,
        'model_unavailable' => RecoveryKind.modelUnavailable,
        'busy' => RecoveryKind.busy,
        _ => switch (status) {
          400 || 415 => RecoveryKind.invalidImage,
          413 => RecoveryKind.imageTooLarge,
          429 => RecoveryKind.busy,
          503 => RecoveryKind.modelUnavailable,
          _ => switch (exception.type) {
            DioExceptionType.receiveTimeout ||
            DioExceptionType.connectionTimeout ||
            DioExceptionType.sendTimeout => RecoveryKind.timeout,
            DioExceptionType.connectionError => RecoveryKind.disconnected,
            _ =>
              status == null
                  ? RecoveryKind.disconnected
                  : RecoveryKind.inferenceFailure,
          },
        },
      };
      return RecognitionFailure(
        kind,
        message ??
            switch (kind) {
              RecoveryKind.timeout =>
                'The server took too long to respond. Please try again.',
              RecoveryKind.busy => 'The server is busy. Please try again.',
              RecoveryKind.disconnected => 'Could not reach the recognition server. Check your connection.',
              RecoveryKind.modelUnavailable =>
                'The selected model is unavailable.',
              RecoveryKind.invalidImage => 'Choose a valid JPEG or PNG image.',
              RecoveryKind.imageTooLarge => 'Choose a smaller image.',
              _ => 'The recognition request failed. Please try again.',
            },
        code: code is String ? code : null,
      );
    }
    return const RecognitionFailure(
      RecoveryKind.inferenceFailure,
      'The recognition response could not be read. Please try again.',
    );
  }

  @override
  void dispose() {
    _disposed = true;
    _request?.cancel();
    super.dispose();
  }
}
