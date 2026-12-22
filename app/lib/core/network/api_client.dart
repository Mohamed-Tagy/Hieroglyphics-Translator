import 'package:dio/dio.dart';

import '../../features/connection/model/server_status.dart';
import '../../features/recognition/model/recognition.dart';
import 'api_config.dart';

class ApiClient {
  ApiClient(this._config) {
    _dio.interceptors.add(
      InterceptorsWrapper(
        onRequest: (options, handler) {
          options.baseUrl =
              options.extra['serverAddress'] as String? ?? _config.baseUrl;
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

  Future<ServerStatus> checkConnection({String? address}) async {
    final extra = <String, dynamic>{'serverAddress': address};
    final healthResponse = await _dio.get<Map<String, dynamic>>(
      '/health',
      options: Options(
        validateStatus: (code) => code == 200 || code == 503,
        extra: extra,
      ),
    );
    final health = ServerHealth.fromJson(healthResponse.data!);
    final modelsResponse = await _dio.get<Map<String, dynamic>>(
      '/models',
      options: Options(extra: extra),
    );
    return ServerStatus(health, ModelCatalog.fromJson(modelsResponse.data!));
  }

  Future<RecognitionResult> predict({
    required RecognitionImage image,
    required RecognitionMode mode,
    required String classifier,
    String? detector,
    required CancelToken cancelToken,
    Duration timeout = const Duration(minutes: 3),
    void Function(int, int)? onSendProgress,
    void Function(int, int)? onReceiveProgress,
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
      onSendProgress: onSendProgress,
      onReceiveProgress: onReceiveProgress,
      options: Options(receiveTimeout: timeout, sendTimeout: timeout),
    );
    return RecognitionResult.fromJson(response.data!);
  }

  void close() => _dio.close(force: true);
}
