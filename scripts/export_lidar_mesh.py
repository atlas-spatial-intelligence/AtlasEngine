"""Export a measured-LiDAR surface, distinct from the 3DGUT appearance model."""
from pathlib import Path
import argparse,json,time,hashlib,shutil
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--job',type=Path,required=True)
args=parser.parse_args()
root=args.job.resolve();out=root/'model/mesh'
frame=root/'export/info/coordinate_frame.json'
if not frame.is_file():
    raise ValueError('Scene must pass the default coordinate-normalization pipeline before mesh export')
coordinates=json.loads(frame.read_text())
if coordinates.get('schema')!='scanner_world_y_up_v1' or coordinates.get('status')!='complete':
    raise ValueError('Unsupported or incomplete coordinate frame')
out.mkdir(parents=True,exist_ok=True)
shutil.copy2(frame,out/'coordinate_frame.json')
source=root/'export/sparse/0/points3D.ply';started=time.time()
pc=o3d.io.read_point_cloud(str(source));original=len(pc.points)
pc=pc.remove_non_finite_points().voxel_down_sample(.04)
pc,_=pc.remove_statistical_outlier(nb_neighbors=24,std_ratio=2.5)
pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=.20,max_nn=40))
x=np.asarray(pc.points);normals=np.asarray(pc.normals)
trajectory=np.loadtxt(root/'export/info/body_trajectory.txt')[:,1:4]
_,idx=cKDTree(trajectory).query(x,workers=8)
flip=np.einsum('ij,ij->i',normals,trajectory[idx]-x)<0
normals[flip]*=-1;pc.normalize_normals()
print('INPUT',original,'FILTERED',len(x),flush=True)
mesh,density=o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc,depth=10,scale=1.05,linear_fit=True,n_threads=16)
print('POISSON',len(mesh.vertices),len(mesh.triangles),flush=True)
tree=cKDTree(x);v=np.asarray(mesh.vertices);distance,_=tree.query(v,workers=8)
mesh.remove_vertices_by_mask((distance>.10)|(np.asarray(density)<np.quantile(density,.01)))
v=np.asarray(mesh.vertices);tri=np.asarray(mesh.triangles);centers=v[tri].mean(axis=1)
dc,_=tree.query(centers,workers=8)
edges=np.max(np.stack([np.linalg.norm(v[tri[:,i]]-v[tri[:,(i+1)%3]],axis=1) for i in range(3)]),axis=0)
mesh.remove_triangles_by_mask((dc>.10)|(edges>.30));mesh.remove_unreferenced_vertices()
mesh.remove_degenerate_triangles();mesh.remove_duplicated_triangles();mesh.remove_duplicated_vertices()
labels,counts,areas=mesh.cluster_connected_triangles()
mesh.remove_triangles_by_mask(np.asarray(counts)[np.asarray(labels)]<100);mesh.remove_unreferenced_vertices()
mesh.compute_vertex_normals()
v=np.asarray(mesh.vertices);dist,ids=tree.query(v,k=3,workers=8);weights=1/np.maximum(dist,1e-5);weights/=weights.sum(axis=1,keepdims=True)
mesh.vertex_colors=o3d.utility.Vector3dVector((np.asarray(pc.colors)[ids]*weights[:,:,None]).sum(axis=1))
assert len(mesh.triangles)>1000 and np.isfinite(v).all()
assert o3d.io.write_triangle_mesh(str(out/'scene_mesh.ply'),mesh,write_ascii=False)
assert o3d.io.write_triangle_mesh(str(out/'scene_mesh.obj'),mesh,write_vertex_colors=True,write_triangle_uvs=False)
check=o3d.io.read_triangle_mesh(str(out/'scene_mesh.ply'));assert len(check.triangles)==len(mesh.triangles) and check.has_vertex_colors()
components=mesh.cluster_connected_triangles()[1]
report=dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),method='Poisson surface reconstruction from measured LiDAR, not Gaussian/SDF extraction',units='meters',coordinate_frame=coordinates['schema'],original_points=original,filtered_points=len(x),normal_orientation='toward nearest body trajectory position (approximation)',voxel_m=.04,poisson_depth=10,max_support_distance_m=.10,max_triangle_edge_m=.30,min_component_triangles=100,vertices=len(mesh.vertices),triangles=len(mesh.triangles),components=len(components),bounds=np.asarray(mesh.get_axis_aligned_bounding_box().get_box_points()).tolist(),watertight=mesh.is_watertight(),vertex_colors=True,uv_texture=False,seconds=time.time()-started)
(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
(out/'README.md').write_text(f"# 走廊 LiDAR 表面网格\n\n彩色三角网格，单位米，已按重力对齐，Y 轴向上，主地面高度归零。由实测 LiDAR 点云进行 Poisson 重建，颜色来自原双鱼眼图像对点云的着色；不是 3DGUT 高斯或 SDF checkpoint 提取。\n\n顶点 {report['vertices']:,}，三角形 {report['triangles']:,}。PLY 包含顶点颜色和法线；OBJ 包含顶点颜色扩展（部分软件不支持），没有 UV 纹理。推荐使用 PLY。\n\n4 cm 点云下采样，删除超出实测点 10 cm 的插值表面及小碎片。未扫描区域、玻璃和稀疏区域可能留孔；不保证水密，不应直接作为制造/打印模型。法线朝向按最近轨迹位置近似估计。详见 report.json。\n")
