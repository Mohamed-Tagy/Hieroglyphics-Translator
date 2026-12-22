import 'package:dio/dio.dart';

import '../../features/connection/model/server_status.dart';
import '../../features/recognition/model/recognition.dart';
import 'api_config.dart';

class ApiClient {
  ApiClient(this._config) {
    _dio.interceptors.add(
      InterceptorsWrapper(
        onRequest: (options, handler) {
          options.baseUrl = _config.baseUrl;
          handler.next(options);
        },
      ),
    );
  }

  final ApiConfig _config;
  final Dio _dio = Dio(
    BaseOptions(
      connectTimeout: const Duration(seconds: 6),
      receiveTimeout: const Duration(seconds: 6),
    ),
  );

  Future<ServerStatus> checkConnection() async {
    final healthResponse = await _dio.get<Map<String, dynamic>>(
      '/health',
      options: Options(validateStatus: (code) => code == 200 || code == 503),
    );
    final health = ServerHealth.fromJson(healthResponse.data!);
    final modelsResponse = await _dio.get<Map<String, dynamic>>('/models');
    return ServerStatus(health, ModelCatalog.fromJson(modelsResponse.data!));
  }

  Future<RecognitionResult> predict({
    required RecognitionImage image,
    required RecognitionMode mode,
    required String classifier,
    String? detector,
    required CancelToken cancelToken,
    Duration timeout = const Duration(minutes: 3),
  }) async {
    final form = FormData.fromMap({
      'image': MultipartFile.fromBytes(
        image.bytes,
        filename: 'image.jpg',
        contentType: DioMediaType('image', 'jpeg'),
      ),
      'classifier': classifier,
      if (mode == RecognitionMode.page) 'detector': detector!,
    });
    final response = await _dio.post<Map<String, dynamic>>(
      mode == RecognitionMode.page ? '/predict/page' : '/predict/crop',
      data: form,
      cancelToken: cancelToken,
      options: Options(receiveTimeout: timeout, sendTimeout: timeout),
    );
    return RecognitionResult.fromJson(response.data!);
  }

  void close() => _dio.close(force: true);
}
