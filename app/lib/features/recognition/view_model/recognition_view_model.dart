import 'package:dio/dio.dart';
import 'package:flutter/foundation.dart';
import 'package:image/image.dart' as img;

import '../../../core/network/api_client.dart';
import '../../connection/model/server_status.dart';
import '../model/recognition.dart';

Uint8List normalizeImage(Uint8List bytes) {
  final decoded = img.decodeImage(bytes);
  if (decoded == null) {
    throw const FormatException('Choose a JPEG or PNG image.');
  }
  final oriented = img.bakeOrientation(decoded);
  if (oriented.width * oriented.height > 16000000) {
    throw const FormatException('Choose an image smaller than 16 megapixels.');
  }
  final result = img.encodeJpg(oriented, quality: 92);
  if (result.length > 10 * 1024 * 1024) {
    throw const FormatException('Choose an image under 10 MiB.');
  }
  return result;
}

class RecognitionViewModel extends ChangeNotifier {
  RecognitionViewModel(this._api);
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
      notifyListeners();
      return true;
    } catch (exception) {
      if (!_disposed) {
        error = exception is FormatException
            ? exception.message
            : 'This image could not be opened.';
        notifyListeners();
      }
      return false;
    }
  }

  Future<RecognitionResult?> analyze() async {
    if (!canAnalyze) {
      error = 'Connect to the server and select available recognition models.';
      notifyListeners();
      return null;
    }
    final token = CancelToken();
    _request = token;
    busy = true;
    error = null;
    result = null;
    notifyListeners();
    try {
      final value = await _api.predict(
        image: image!,
        mode: mode,
        classifier: classifier!,
        detector: detector,
        cancelToken: token,
      );
      if (_request != token || _disposed) return null;
      result = value;
      return value;
    } catch (exception) {
      if (_request == token && !token.isCancelled) {
        error = errorMessage(exception);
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

  Future<RecognitionResult> compare(String id, CancelToken token) =>
      _api.predict(
        image: image!,
        mode: RecognitionMode.crop,
        classifier: id,
        cancelToken: token,
      );

  void cancel() {
    _request?.cancel();
    _request = null;
    busy = false;
    if (!_disposed) notifyListeners();
  }

  static String errorMessage(Object exception) {
    if (exception is DioException) {
      final data = exception.response?.data;
      if (data is Map && data['error'] is Map) {
        final message = (data['error'] as Map)['message'];
        if (message is String) return message;
      }
      if (exception.type == DioExceptionType.receiveTimeout ||
          exception.type == DioExceptionType.connectionTimeout) {
        return 'The server took too long to respond. Please try again.';
      }
      if (exception.response?.statusCode == 429) {
        return 'The server is busy. Please try again.';
      }
      return 'Could not reach the recognition server. Check your connection.';
    }
    return 'The recognition response could not be read. Please try again.';
  }

  @override
  void dispose() {
    _disposed = true;
    _request?.cancel();
    super.dispose();
  }
}
