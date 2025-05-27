import open3d as o3d
import laspy
import numpy as np

class PointCloudOps:

    @staticmethod
    def view_pointcloud(data_path = ""):
        print("Load a ply point cloud, print it, and render it")

        sample_ply_data = o3d.data.PLYPointCloud()
        #pcd = o3d.io.read_point_cloud(sample_ply_data.path)

        pcd = o3d.io.read_point_cloud(data_path)
        o3d.visualization.draw_geometries([pcd],
                                          zoom=0.3412,
                                          front=[0.4257, -0.2125, -0.8795],
                                          lookat=[2.6172, 2.0475, 1.532],
                                          up=[-0.0694, -0.9768, 0.2024])

    @staticmethod
    def create_viewer(points: np.ndarray):
        # Define the point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points[:, :3])
        pcd.colors = o3d.utility.Vector3dVector(points[:, 3:6] / 255)

        # Visualize the point cloud and save the image
        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(visible=True, width=1000, height=700)
        vis.add_geometry(pcd)
        render = vis.get_render_option()
        render.point_size = 1
        render.background_color = np.asarray([0, 0, 0])
        vis.run()