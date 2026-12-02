
# -*- coding: utf-8 -*-
"""
睿抗机器人大赛 2026 - Open3D 3D点云分割模块
=====================================
用途: 将相机B深度图转换为3D点云，进行物体分割和聚类

比赛角色:
    - 任务二: 分割未知高度的工件
    - 提取3D包围盒 → 计算物体尺寸

算法流程:
    1. 深度图 → 反投影点云
    2. ROI裁剪（只保留工作区域）
    3. 体素下采样（5mm）
    4. 统计滤波去离群
    5. RANSAC平面分割（去除桌面）
    6. DBSCAN聚类（分离不同物体）
    7. 计算包围盒和尺寸

使用方式:
    from segmentor import PointCloudSegmentor
    seg = PointCloudSegmentor()
    pcd = seg.depth_to_pointcloud(depth, intrinsics, roi)
    clusters = seg.process(pcd)
    # 返回: [{'center': (x,y,z), 'size': (lx,ly,lz), ...}]

关键参数:
    - VOXEL_SIZE: 0.005m (体素大小)
    - DBSCAN_EPS: 0.02m (聚类邻域)
    - RANSAC: 去除桌面平面

注意:
    - 依赖 open3d 库
    - 点云处理较慢 (~100ms/帧)
    - 可通过调整参数优化速度
"""

import numpy as np
import open3d as o3d

from src.vision.shape import classify_shape


class PointCloudSegmentor:
    """点云分割器"""
    
    def __init__(self, voxel_size=0.005, ransac_dist=0.01, 
                 dbscan_eps=0.02, dbscan_min_points=100):
        """
        初始化分割器
        
        Args:
            voxel_size: 体素下采样大小(米)
            ransac_dist: RANSAC平面分割距离阈值
            dbscan_eps: DBSCAN邻域半径(米)
            dbscan_min_points: DBSCAN最小点数
        """
        self.voxel_size = voxel_size
        self.ransac_dist = ransac_dist
        self.dbscan_eps = dbscan_eps
        self.dbscan_min_points = dbscan_min_points
        
    def depth_to_pointcloud(self, depth_image, intrinsics, roi=None):
        """
        深度图转点云
        
        Args:
            depth_image: 深度图 (H, W) float32, 单位米
            intrinsics: RealSense内参对象
            roi: 工作区域 [x_min, x_max, y_min, y_max, z_min, z_max]
            
        Returns:
            pcd: Open3D点云对象
        """
        H, W = depth_image.shape
        
        # 创建点云
        points = []
        colors = []
        
        # 相机内参
        fx = intrinsics.fx
        fy = intrinsics.fy
        cx = intrinsics.ppx
        cy = intrinsics.ppy
        
        # 反投影到3D
        for v in range(0, H, 2):  # 间隔采样加速
            for u in range(0, W, 2):
                z = depth_image[v, u]
                if z <= 0 or z > 2.0:  # 深度过滤
                    continue
                    
                x = (u - cx) * z / fx
                y = (v - cy) * z / fy
                
                # ROI过滤
                if roi is not None:
                    if not (roi[0] <= x <= roi[1] and roi[2] <= y <= roi[3] and roi[4] <= z <= roi[5]):
                        continue
                
                points.append([x, y, z])
        
        # 创建点云
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.array(points))
        
        print(f"原始点云: {len(pcd.points)} 点")
        return pcd
    
    def process(self, pcd):
        """
        处理点云: 下采样 → 滤波 → 去平面 → 聚类
        
        Args:
            pcd: 输入点云
            
        Returns:
            clusters: list of dict
                {
                    'points': np.array (N, 3),
                    'center': np.array (3,),
                    'bbox': o3d.geometry.OrientedBoundingBox,
                    'size': (lx, ly, lz)
                }
        """
        if len(pcd.points) == 0:
            return []
        
        # 1. 体素下采样
        pcd_down = pcd.voxel_down_sample(voxel_size=self.voxel_size)
        print(f"下采样后: {len(pcd_down.points)} 点")
        
        if len(pcd_down.points) < 100:
            return []
        
        # 2. 统计滤波去离群
        pcd_filter, _ = pcd_down.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=2.0
        )
        print(f"滤波后: {len(pcd_filter.points)} 点")
        
        if len(pcd_filter.points) < 100:
            return []
        
        # 3. RANSAC平面分割(去桌面)
        plane_model, inliers = pcd_filter.segment_plane(
            distance_threshold=self.ransac_dist,
            ransac_n=3,
            num_iterations=1000
        )
        # 去除平面点
        inlier_cloud = pcd_filter.select_by_index(inliers)
        object_cloud = pcd_filter.select_by_index(inliers, invert=True)
        print(f"去平面后: {len(object_cloud.points)} 点")
        
        if len(object_cloud.points) < 100:
            return []
        
        # 4. DBSCAN聚类
        labels = np.array(object_cloud.cluster_dbscan(
            eps=self.dbscan_eps,
            min_points=self.dbscan_min_points
        ))
        
        # 提取聚类
        clusters = []
        unique_labels = set(labels)
        if -1 in unique_labels:
            unique_labels.remove(-1)  # 去除噪声点
        
        print(f"检测到 {len(unique_labels)} 个聚类")
        
        for label in unique_labels:
            # 获取该聚类的点
            indices = np.where(labels == label)[0]
            cluster_points = np.asarray(object_cloud.points)[indices]
            
            # 计算中心
            center = cluster_points.mean(axis=0)
            
            # 计算包围盒
            cluster_pcd = o3d.geometry.PointCloud()
            cluster_pcd.points = o3d.utility.Vector3dVector(cluster_points)
            bbox = cluster_pcd.get_axis_aligned_bounding_box()
            
            # 计算尺寸
            bbox_min = bbox.get_min_bound()
            bbox_max = bbox.get_max_bound()
            size = bbox_max - bbox_min
            
            clusters.append({
                'points': cluster_points,
                'center': center,
                'bbox': bbox,
                'size': size,
                'label': int(label)
            })
        
        return clusters
    
    def classify_shape(self, cluster):
        """
        分类形状(立方体 vs 圆柱体)

        Args:
            cluster: 聚类信息

        Returns:
            shape_type: 'cube' 或 'cylinder'
        """
        # 共享工具: 按XY截面圆度分类 (见 src/vision/shape.py)
        return classify_shape(cluster['points'])


if __name__ == "__main__":
    # 测试
    segmentor = PointCloudSegmentor()
    
    # 创建测试点云
    pcd = o3d.geometry.PointCloud()
    points = np.random.rand(1000, 3) * 0.5
    pcd.points = o3d.utility.Vector3dVector(points)
    
    clusters = segmentor.process(pcd)
    print(f"聚类数: {len(clusters)}")
