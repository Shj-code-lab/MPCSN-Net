import rasterio
import numpy as np
import cv2
import os
import tensorflow as tf
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import mean_squared_error as mse
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Conv2D, Lambda, Input, Concatenate,
                                     UpSampling2D, Multiply, Add)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
import time
from scipy.ndimage import sobel


# 地形约束模块
class TopographicConstraints:
    @staticmethod
    def calculate_slope(dem, cell_size=1):
        """计算DEM坡度图"""
        dx = sobel(dem, axis=1) / (8 * cell_size)
        dy = sobel(dem, axis=0) / (8 * cell_size)
        slope = np.arctan(np.sqrt(dx ** 2 + dy ** 2)) * 180 / np.pi
        return slope

    @staticmethod
    def slope_constraint_loss(y_true, y_pred):
        """坡度一致性损失函数"""
        # 计算预测DEM的坡度
        dy_pred = y_pred[:, 1:, :] - y_pred[:, :-1, :]
        dx_pred = y_pred[:, :, 1:] - y_pred[:, :, :-1]

        # 计算真实DEM的坡度
        dy_true = y_true[:, 1:, :] - y_true[:, :-1, :]
        dx_true = y_true[:, :, 1:] - y_true[:, :, :-1]

        # 计算坡度差异
        slope_diff = K.mean(K.abs(dy_pred - dy_true)) + K.mean(K.abs(dx_pred - dx_true))
        return slope_diff


# 多尺度特征提取模块
def multi_scale_feature_extractor(x, filters=32):
    # 并行多尺度卷积
    conv1 = Conv2D(filters, (3, 3), padding='same', activation='relu')(x)
    conv2 = Conv2D(filters, (5, 5), padding='same', activation='relu')(x)
    conv3 = Conv2D(filters, (7, 7), padding='same', activation='relu')(x)

    # 特征融合
    merged = Concatenate()([conv1, conv2, conv3])
    return merged


# 通道注意力模块
def channel_attention(x, reduction_ratio=8):
    channels = K.int_shape(x)[-1]
    shared_layer = [Conv2D(channels // reduction_ratio, (1, 1), activation='relu', padding='same'),
                    Conv2D(channels, (1, 1), activation='sigmoid', padding='same')]

    # 全局平均池化
    gap = Lambda(lambda y: K.mean(y, axis=[1, 2], keepdims=True))(x)
    # 两层MLP
    for layer in shared_layer:
        gap = layer(gap)
    return Multiply()([x, gap])


# 构建MPCSD-Net模型
def build_mpcsd_net(scale_factor=4):
    """构建多尺度物理约束自蒸馏网络"""
    input_shape = (None, None, 1)
    teacher_input = Input(shape=input_shape, name='teacher_input')
    student_input = Input(shape=input_shape, name='student_input')

    # 教师网络
    # 多尺度特征提取
    features = multi_scale_feature_extractor(teacher_input)

    # 高频残差学习
    x = Conv2D(64, (3, 3), padding='same', activation='relu')(features)
    x = Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = channel_attention(x)

    # 上采样分支
    up_x = UpSampling2D(size=(scale_factor, scale_factor), interpolation='bilinear')(x)
    up_x = Conv2D(32, (3, 3), padding='same', activation='relu')(up_x)
    teacher_output = Conv2D(1, (3, 3), padding='same', name='teacher_output')(up_x)

    # 学生网络
    s_features = multi_scale_feature_extractor(student_input, filters=16)
    s_x = Conv2D(32, (3, 3), padding='same', activation='relu')(s_features)
    s_x = Conv2D(32, (3, 3), padding='same', activation='relu')(s_x)
    s_x = channel_attention(s_x)

    # 上采样
    s_up = UpSampling2D(size=(scale_factor, scale_factor), interpolation='bilinear')(s_x)
    s_up = Conv2D(16, (3, 3), padding='same', activation='relu')(s_up)
    student_output = Conv2D(1, (3, 3), padding='same', name='student_output')(s_up)

    # 自蒸馏模型
    model = Model(inputs=[teacher_input, student_input],
                  outputs=[teacher_output, student_output],
                  name='MPCSD_Net')
    return model


# 修改后的自定义损失函数
def get_custom_loss():
    def teacher_loss(y_true, y_pred):
        """教师网络损失函数"""
        mse_loss = K.mean(K.square(y_true - y_pred))

        # 坡度约束损失 (移除通道维度)
        y_pred_2d = K.squeeze(y_pred, axis=-1)
        y_true_2d = K.squeeze(y_true, axis=-1)

        dy_pred = y_pred_2d[:, 1:, :] - y_pred_2d[:, :-1, :]
        dx_pred = y_pred_2d[:, :, 1:] - y_pred_2d[:, :, :-1]
        dy_true = y_true_2d[:, 1:, :] - y_true_2d[:, :-1, :]
        dx_true = y_true_2d[:, :, 1:] - y_true_2d[:, :, :-1]

        slope_loss = K.mean(K.abs(dy_pred - dy_true)) + K.mean(K.abs(dx_pred - dx_true))
        return mse_loss + 0.1 * slope_loss

    def student_loss(y_true, y_pred):
        """学生网络损失函数"""
        return K.mean(K.square(y_true - y_pred))

    def distill_loss(y_true, y_pred):
        """蒸馏损失"""
        teacher_pred, student_pred = y_pred[0], y_pred[1]
        return 0.05 * K.mean(K.square(teacher_pred - student_pred))

    return {'teacher_output': teacher_loss,
            'student_output': student_loss}, distill_loss


# 数据加载函数
def load_dem(file_path):
    """加载DEM数据并返回数组和元数据"""
    with rasterio.open(file_path) as src:
        dem = src.read(1)
        profile = src.profile

    # 处理NoData值
    dem = dem.astype('float32')
    dem[dem == profile['nodata']] = np.nan
    dem_mean = np.nanmean(dem)
    dem = np.where(np.isnan(dem), dem_mean, dem)

    return dem, profile


# 数据保存函数
def save_dem(array, profile, output_path, metrics=None, scale_factor=None):
    """保存DEM数据"""
    profile.update({
        'driver': 'GTiff',
        'height': array.shape[0],
        'width': array.shape[1],
        'dtype': array.dtype,
        'count': 1
    })

    if scale_factor is not None:
        profile.update({
            'transform': rasterio.Affine(
                profile['transform'].a / scale_factor,
                profile['transform'].b,
                profile['transform'].c,
                profile['transform'].d,
                profile['transform'].e / scale_factor,
                profile['transform'].f
            )
        })

    if metrics is not None:
        metrics_file = os.path.splitext(output_path)[0] + '_metrics_16.txt'
        with open(metrics_file, 'w') as f:
            f.write("DEM Super-Resolution Evaluation Metrics\n")
            f.write("=" * 50 + "\n")
            f.write(f"Scale Factor: {scale_factor}x\n")
            f.write(f"PSNR: {metrics['psnr']:.4f} dB\n")
            f.write(f"RMSE: {metrics['rmse']:.4f} m\n")
            f.write(f"SSIM: {metrics['ssim']:.4f}\n")
            f.write(f"Processing Time: {metrics['time']:.2f} seconds\n")

    print(f"DEM saved to {output_path}")
    if metrics:
        print(f"Metrics saved to {metrics_file}")

    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(array, 1)


# 指标计算函数
def calculate_metrics(hr_true, hr_pred, data_range):
    """计算超分辨率评估指标"""
    hr_true = hr_true * data_range
    hr_pred = hr_pred * data_range

    metrics = {
        'psnr': psnr(hr_true, hr_pred, data_range=data_range),
        'ssim': ssim(hr_true, hr_pred, data_range=data_range),
        'rmse': np.sqrt(mse(hr_true, hr_pred))
    }
    return metrics


# 生成训练补丁
def generate_patches(lr_img, hr_img, patch_size, stride, scale_factor):
    """生成训练用的低分辨率和高分辨率补丁对"""
    lr_patches = []
    hr_patches = []

    h, w = lr_img.shape
    hr_patch_size = patch_size * scale_factor

    for i in range(0, h - patch_size + 1, stride):
        for j in range(0, w - patch_size + 1, stride):
            lr_patch = lr_img[i:i + patch_size, j:j + patch_size]
            hr_patch = hr_img[i * scale_factor:(i + patch_size) * scale_factor,
                       j * scale_factor:(j + patch_size) * scale_factor]

            lr_patches.append(lr_patch)
            hr_patches.append(hr_patch)

    return np.array(lr_patches), np.array(hr_patches)


# 改进的数据预处理函数
def preprocess_data(dem, scale_factor=8):
    """数据预处理"""
    # 保存原始统计信息
    original_min = np.min(dem)
    original_max = np.max(dem)

    # 计算数据范围
    data_range = original_max - original_min

    # 处理所有值相同的情况
    if data_range == 0:
        data_range = 1.0

    # 双三次插值生成高分辨率参考
    hr_ref = cv2.resize(dem,
                        (dem.shape[1] * scale_factor, dem.shape[0] * scale_factor),
                        interpolation=cv2.INTER_CUBIC)

    # 归一化到[0,1]范围
    lr_norm = (dem - original_min) / data_range
    hr_norm = (hr_ref - original_min) / data_range

    return lr_norm, hr_norm, original_min, data_range


# 训练函数
def train_model(model, lr_patches, hr_patches, epochs=10, batch_size=32):
    """训练自蒸馏模型"""
    teacher_input = np.expand_dims(lr_patches, axis=-1)
    student_input = np.expand_dims(lr_patches, axis=-1)
    hr_target = np.expand_dims(hr_patches, axis=-1)

    # 获取损失函数
    loss_funcs, distill_loss = get_custom_loss()

    # 编译模型
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss=loss_funcs,
                  loss_weights=[1.0, 0.5],  # 教师网络权重更高
                  metrics={'teacher_output': 'mse', 'student_output': 'mse'})

    # 训练
    history = model.fit([teacher_input, student_input],
                        {'teacher_output': hr_target, 'student_output': hr_target},
                        batch_size=batch_size,
                        epochs=epochs,
                        validation_split=0.2,
                        verbose=1)

    # 绘制训练曲线
    plt.figure(figsize=(10, 5))
    plt.plot(history.history['loss'], label='Total Loss')
    plt.plot(history.history['teacher_output_loss'], label='Teacher Loss')
    plt.plot(history.history['student_output_loss'], label='Student Loss')
    plt.title('MPCSD-Net Training History')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()
    plt.savefig('hyd_training_curve_16.png')
    plt.close()

    return model


# 预测函数
def predict_with_student(model, lr_input):
    """使用学生网络进行轻量级预测"""
    student_model = Model(inputs=model.input[1], outputs=model.output[1])

    start_time = time.time()
    lr_input_expanded = np.expand_dims(lr_input, axis=-1)
    sr_output = student_model.predict(np.expand_dims(lr_input_expanded, axis=0))[0, ..., 0]
    processing_time = time.time() - start_time

    return sr_output, processing_time


# 主函数
def main():
    # 参数设置
    input_path = r"C:\Users\admin\Desktop\hyd\hyd.tif"  # 替换为你的DEM文件路径
    output_path = r"C:\Users\admin\Desktop\hyd\hyd16.tif"
    scale_factor = 16
    patch_size = 32
    stride = 16
    epochs = 50
    batch_size = 32

    # 加载数据
    dem, profile = load_dem(input_path)

    # 打印原始DEM信息
    print(f"原始DEM数值范围: 最小值={dem.min():.2f}, 最大值={dem.max():.2f}")

    # 预处理 - 现在返回原始最小值和数据范围
    lr_norm, hr_norm, original_min, data_range = preprocess_data(dem, scale_factor)

    # 生成训练数据
    lr_patches, hr_patches = generate_patches(lr_norm, hr_norm, patch_size, stride, scale_factor)

    # 构建并训练模型
    print("构建和训练模型...")
    model = build_mpcsd_net(scale_factor)
    model = train_model(model, lr_patches, hr_patches, epochs, batch_size)

    # 预测
    print("进行预测...")
    lr_input = lr_norm
    sr_output, processing_time = predict_with_student(model, lr_input)

    # 计算指标
    metrics = calculate_metrics(hr_norm, sr_output, data_range)
    metrics['time'] = processing_time

    # 反归一化输出 - 使用原始最小值和数据范围
    sr_output = sr_output * data_range + original_min

    # 确保输出范围与原始数据一致
    sr_output = np.clip(sr_output, original_min, original_min + data_range)

    # 打印输出范围的调试信息
    print(f"反归一化后范围检查: 最小值={sr_output.min():.2f}, 最大值={sr_output.max():.2f}")

    # 保存结果
    save_dem(sr_output, profile, output_path, metrics, scale_factor)

    # 可视化比较
    plt.figure(figsize=(15, 5))

    # 原始DEM
    plt.subplot(141)
    plt.imshow(dem, cmap='terrain', vmin=original_min, vmax=original_min + data_range)
    plt.title('Original DEM')
    plt.colorbar()

    # 双三次插值结果
    bicubic = cv2.resize(dem, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)
    plt.subplot(142)
    plt.imshow(bicubic, cmap='terrain', vmin=original_min, vmax=original_min + data_range)
    plt.title('Bicubic Interpolation')
    plt.colorbar()

    # MPCSD-Net输出
    plt.subplot(143)
    plt.imshow(sr_output, cmap='terrain', vmin=original_min, vmax=original_min + data_range)
    plt.title('MPCSD-Net Output')
    plt.colorbar()

    # 预测坡度
    plt.subplot(144)
    plt.imshow(TopographicConstraints.calculate_slope(sr_output), cmap='jet')
    plt.title('Predicted Slope')
    plt.colorbar()
    plt.tight_layout()
    plt.savefig('hyd_comparison_16.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"处理完成。结果保存到 {output_path}")
    print(f"原始DEM范围: {original_min:.2f} - {(original_min + data_range):.2f}")
    print(f"输出DEM范围: {sr_output.min():.2f} - {sr_output.max():.2f}")
    print("指标:")
    print(f"PSNR: {metrics['psnr']:.2f} dB")
    print(f"SSIM: {metrics['ssim']:.4f}")
    print(f"RMSE: {metrics['rmse']:.2f}")
    print(f"处理时间: {metrics['time']:.2f} 秒")


if __name__ == '__main__':
    # 设置GPU显存自动增长
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)

    # 设置TF日志级别
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

    # 设置浮点精度
    tf.keras.backend.set_floatx('float32')

    main()
