import numpy as np
import nibabel as nib
import gzip
import os
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix

# 设置matplotlib参数
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.max_open_warning'] = 0


def load_nii_gz_file(filepath, if_ROI=False):
    """读取.nii.gz文件并返回图像数组和元数据
    data[nz,ny,nx], affine=
    [x,0,0,x_origin;
    0,y,0,y_origin;
    0,0,z,z_origin;
    0,0,0,0]
    """
    img = nib.load(filepath)
    data = img.get_fdata()
    affine = img.affine
    header = img.header

    # print(affine)
    data = data.transpose(2, 1, 0)
    for index in range(3):
        if affine[index, index] < 0:
            data = np.flip(data, axis=2 - index)
            affine[index, index] = - affine[index, index]
            affine[index, 3] = affine[index, 3] - data.shape[int(2 - index)] * affine[index, index]
            affine = affine #mm

    # print(f"成功加载文件: {os.path.basename(filepath)}")
    # print(f"数据形状: {data.shape}")
    # print(f"数据类型: {data.dtype}")
    # print(f"数据范围: [{np.min(data):.2f}, {np.max(data):.2f}]")

    if if_ROI:
        data = data > 0
    return data, affine, header


def save_z_slices_jet(data, original_filename, affine, output_dir="output_nii_slices5", save_format="png", dpi=150):
    """
    将3D图像逐z层的jet色彩映射图保存为图片文件（带物理坐标的XY标签）
    """
    # 检查数据维度
    if len(data.shape) != 3:
        print(f"\n⚠️ 数据维度为 {len(data.shape)}，不是3D数据，无法保存逐z层图片")
        return

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n📁 图片将保存到目录: {os.path.abspath(output_dir)}")

    # 获取全局参数
    z_total = data.shape[0]
    vmin, vmax = np.min(data), np.max(data)
    y_size, x_size = data.shape[1], data.shape[2]  # 像素尺寸

    # 计算物理坐标范围（mm，医学图像通用单位）
    x_min = affine[0, 3]
    x_max = affine[0, 0] * x_size + affine[0, 3]
    y_min = affine[1, 3]
    y_max = affine[1, 1] * y_size + affine[1, 3]
    xy_range = [x_min, x_max, y_min, y_max]  # 匹配imshow的extent参数

    # 遍历每个z层并保存
    for z_idx in range(z_total):
        fig, ax = plt.subplots(figsize=(10, 8))

        # 绘制当前z层（jet色彩映射，使用物理坐标范围）
        im = ax.imshow(data[z_idx, :, :], cmap='jet', vmin=vmin, vmax=vmax,
                       extent=xy_range)  # extent为物理坐标范围

        # ===== 核心修改1：更新XY轴标签（含物理坐标+单位）=====
        # X轴标签：物理坐标范围（mm）+ 像素尺寸
        ax.set_xlabel(
            f'X Coordinate (mm) | Pixel Size: {x_size}\nRange: [{x_min:.2f}, {x_max:.2f}]',
            fontsize=12, fontweight='bold'
        )
        # Y轴标签：物理坐标范围（mm）+ 像素尺寸
        ax.set_ylabel(
            f'Y Coordinate (mm) | Pixel Size: {y_size}\nRange: [{y_min:.2f}, {y_max:.2f}]',
            fontsize=12, fontweight='bold'
        )
        ax.tick_params(axis='both', labelsize=10)

        # ===== 核心修改2：刻度匹配物理坐标（而非像素坐标）=====
        # 计算物理坐标的刻度间隔（每10个像素对应物理坐标间隔）
        tick_interval_x_phys = (x_max - x_min) / 10  # X轴分10个刻度
        tick_interval_y_phys = (y_max - y_min) / 10  # Y轴分10个刻度
        # 设置物理坐标刻度（保留2位小数，更清晰）
        ax.set_xticks(np.arange(x_min, x_max + tick_interval_x_phys, tick_interval_x_phys))
        ax.set_yticks(np.arange(y_min, y_max + tick_interval_y_phys, tick_interval_y_phys))
        # 刻度标签格式化（2位小数）
        ax.set_xticklabels([f'{x:.2f}' for x in ax.get_xticks()])
        ax.set_yticklabels([f'{y:.2f}' for y in ax.get_yticks()])

        # 添加网格线（匹配物理坐标）
        ax.grid(True, alpha=0.3, linestyle='--', color='black')

        # 添加颜色条和标题
        plt.colorbar(im, ax=ax, label='Intensity', shrink=0.8)
        ax.set_title(
            f'File: {original_filename}\nZ-Slice: {z_idx + 1}/{z_total} (Index: {z_idx})\n'
            f'Range: [{np.min(data[z_idx, :, :]):.2f}, {np.max(data[z_idx, :, :]):.2f}]',
            fontsize=11, pad=10
        )

        # 构建保存文件名
        base_name = os.path.splitext(os.path.splitext(original_filename)[0])[0]
        save_filename = f"{base_name}_zslices_z{z_idx}.{save_format}"
        save_path = os.path.join(output_dir, save_filename)

        # 保存图片
        plt.savefig(
            save_path,
            dpi=dpi,
            bbox_inches='tight',
            facecolor='white',
            edgecolor='none'
        )
        plt.close(fig)

        # 打印进度
        if (z_idx + 1) % 10 == 0 or z_idx + 1 == z_total:
            print(f"✅ 已保存 {z_idx + 1}/{z_total} 层 -> {save_filename}")

    print(f"\n🎉 所有层保存完成！共保存 {z_total} 张图片到: {os.path.abspath(output_dir)}")


# 使用示例
# if __name__ == "__main__":
#     filepath = "image5.nii.gz"  # 替换为你的文件路径
#
#     if os.path.exists(filepath):
#         data, affine, header = load_nii_gz_file(filepath)
#         if data is not None:
#             save_z_slices_jet(
#                 data=data,
#                 original_filename=os.path.basename(filepath),
#                 affine=affine,  # 传入affine矩阵
#                 output_dir = "output_nii_slices5",
#                 save_format="png",
#                 dpi=200
#             )
#         print(affine)
#     else:
#         print(f"❌ 文件不存在: {filepath}")