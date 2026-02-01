
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/filter.h>

#include <pcl/kdtree/kdtree.h>
#include <pcl/segmentation/extract_clusters.h>

#include <deque>
#include <vector>
#include <limits>
#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>

#include <pcl/features/normal_3d.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/ModelCoefficients.h>

// ---------------------
// Buffer element
// ---------------------
struct TimeCloud
{
  rclcpp::Time stamp;
  pcl::PointCloud<pcl::PointXYZ>::Ptr cloud;
};

// pack key
static inline uint64_t pack2i(int a, int b)
{
  return (uint64_t)(uint32_t)a << 32 | (uint32_t)b;
}

// ---------------------
// helper: fixed color from id
// ---------------------
static inline void color_from_id(int id, uint8_t& r, uint8_t& g, uint8_t& b)
{
  uint32_t x = (uint32_t)id * 2654435761u;  // Knuth hash
  r = (uint8_t)((x >>  0) & 0xFF);
  g = (uint8_t)((x >>  8) & 0xFF);
  b = (uint8_t)((x >> 16) & 0xFF);

  if((int)r + (int)g + (int)b < 120){
    r = (uint8_t)std::min(255, (int)r + 80);
    g = (uint8_t)std::min(255, (int)g + 80);
    b = (uint8_t)std::min(255, (int)b + 80);
  }
}

class WeedNode : public rclcpp::Node
{
public:
  WeedNode() : Node("weed_node")
  {
    // ---- params ----
    this->declare_parameter("input_topic", "/cloud_registered");
    this->declare_parameter("ground_topic", "/cell_ground");

    this->declare_parameter("short_window", 0.30);          // [s]
    this->declare_parameter("short_voxel",  0.05);          // [m]
    this->declare_parameter("range_max",    0.0);           // [m] 0 = no limit

    this->declare_parameter("cluster_tolerance", 0.15);     // [m]
    this->declare_parameter("min_cluster_size",  30);       // [pts]
    this->declare_parameter("max_cluster_size",  200000);   // [pts]

    this->declare_parameter("publish_raw_short_cloud", false);

    // ---- ground map params ----
    this->declare_parameter("ground_cell_size", 0.20);      // Identification側セルサイズ
    this->declare_parameter("weed_cell_size",   0.05);      // （今回はヒストグラムで点数カウントなので未使用でもOK）

    // ---- bands ratios (zrel/h) ----
    this->declare_parameter("bot_ratio", 0.30);
    this->declare_parameter("mid_lo_ratio", 0.35);
    this->declare_parameter("mid_hi_ratio", 0.45);
    this->declare_parameter("top_ratio", 0.70);

    // ---- weed decision thresholds ----
    this->declare_parameter("min_h", 0.08);                 // hが小さすぎるクラスタは対象外
    this->declare_parameter("mid_ratio_max", 0.01);         // 中層点が少ない

    // ---- h (percentile) + height histogram ----
    this->declare_parameter("h_percentile", 0.95);          // 0.90 or 0.95 推奨（maxよりノイズ耐性）
    this->declare_parameter("height_nbin", 5);              // 0..h を等分するbin数
    this->declare_parameter("peak_ratio_min", 0.50);        // max(hist)/sum(hist)
    this->declare_parameter("peak_center_min", 0.70);       // (peak_bin+0.5)/nbin が上側にある

    // ---- ROI box ----
    this->declare_parameter("use_roi", false);
    this->declare_parameter("roi_x_min", 0.0);
    this->declare_parameter("roi_x_max",  1.5);
    this->declare_parameter("roi_y_min", -0.5);
    this->declare_parameter("roi_y_max",  0.5);

    // ---- cylinder (trunk) detection ----
    this->declare_parameter("enable_cylinder", true);
    this->declare_parameter("cyl_normal_radius", 0.20);      // [m] normals radius
    this->declare_parameter("cyl_normal_k", 20);              // 0 => radius search, >0 => KSearch
    this->declare_parameter("cyl_max_iterations", 500);
    this->declare_parameter("cyl_distance_threshold", 0.05);  // [m]
    this->declare_parameter("cyl_normal_distance_weight", 0.1);

    this->declare_parameter("cyl_radius_min", 0.03);          // [m]
    this->declare_parameter("cyl_radius_max", 0.20);          // [m]
    this->declare_parameter("cyl_min_inliers", 60);

    this->declare_parameter("cyl_use_axis_constraint", true);
    this->declare_parameter("cyl_axis_eps_deg", 20.0);        // [deg] axis tolerance around +Z

    // ---- pub/sub ----
    const std::string input_topic  = this->get_parameter("input_topic").as_string();
    const std::string ground_topic = this->get_parameter("ground_topic").as_string();

    sub_cloud_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
      input_topic, rclcpp::SensorDataQoS(),
      std::bind(&WeedNode::cb_cloud, this, std::placeholders::_1));

    sub_ground_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
      ground_topic, 10,
      std::bind(&WeedNode::cb_ground, this, std::placeholders::_1));

    pub_weed_colored_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/weed_colored", 10);
    pub_short_cloud_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/short_cloud", 10);
    pub_cluster_colored_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cluster_colored", 10);
    pub_weed_points_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/weed_points", 10);

    // cylinder inliers (obstacle)
    pub_trunk_points_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/trunk_points", 10);

    RCLCPP_INFO(this->get_logger(),
      "weed_node started. sub=%s ground=%s pub=/weed_colored /cluster_colored /weed_points /trunk_points",
      input_topic.c_str(), ground_topic.c_str());
  }

private:
  // ---------------------------
  // ground callback
  // ---------------------------
  void cb_ground(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
  {
    pcl::PointCloud<pcl::PointXYZ>::Ptr g(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::fromROSMsg(*msg, *g);

    double gcell = this->get_parameter("ground_cell_size").as_double();

    std::unordered_map<uint64_t, float> new_map;
    new_map.reserve(g->points.size() * 2);

    for(const auto& p : g->points){
      if(!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
      int ix = (int)std::floor((double)p.x / gcell);
      int iy = (int)std::floor((double)p.y / gcell);
      new_map[pack2i(ix,iy)] = (float)p.z;
    }

    ground_map_ = std::move(new_map);
    has_ground_map_ = !ground_map_.empty();

    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
      "ground_map updated: cells=%zu", ground_map_.size());
  }

  // ground z lookup (20cm map -> nearest)
  bool lookup_ground_z(double x, double y, float& z_out) const
  {
    if(!has_ground_map_) return false;

    double gcell = this->get_parameter("ground_cell_size").as_double();
    int ix = (int)std::floor(x / gcell);
    int iy = (int)std::floor(y / gcell);

    auto it = ground_map_.find(pack2i(ix,iy));
    if(it != ground_map_.end()){
      z_out = it->second;
      return true;
    }

    // fallback: search neighbors (1 ring)
    float best_d2 = std::numeric_limits<float>::infinity();
    bool found = false;

    for(int dy=-1; dy<=1; ++dy){
      for(int dx=-1; dx<=1; ++dx){
        auto jt = ground_map_.find(pack2i(ix+dx, iy+dy));
        if(jt == ground_map_.end()) continue;

        double cx = (double)(ix+dx + 0.5) * gcell;
        double cy = (double)(iy+dy + 0.5) * gcell;
        float d2 = (float)((x-cx)*(x-cx) + (y-cy)*(y-cy));
        if(d2 < best_d2){
          best_d2 = d2;
          z_out = jt->second;
          found = true;
        }
      }
    }
    return found;
  }

  // ---------------------------
  // cylinder detection for one cluster cloud
  // ---------------------------
  bool detect_cylinder_cluster(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    pcl::PointIndices& inliers_out,
    pcl::ModelCoefficients& coeff_out)
  {
    inliers_out.indices.clear();
    coeff_out.values.clear();

    if(!this->get_parameter("enable_cylinder").as_bool()) return false;
    if(!cloud || cloud->points.size() < 50) return false;

    // normals
    pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>);
    pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> ne;
    ne.setInputCloud(cloud);

    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
    tree->setInputCloud(cloud);
    ne.setSearchMethod(tree);

    int k = this->get_parameter("cyl_normal_k").as_int();
    double rad = this->get_parameter("cyl_normal_radius").as_double();
    if(k > 0) ne.setKSearch(k);
    else      ne.setRadiusSearch(rad);

    ne.compute(*normals);
    if(normals->points.size() != cloud->points.size()) return false;

    // cylinder RANSAC from normals
    pcl::SACSegmentationFromNormals<pcl::PointXYZ, pcl::Normal> seg;
    seg.setOptimizeCoefficients(true);
    seg.setModelType(pcl::SACMODEL_CYLINDER);
    seg.setMethodType(pcl::SAC_RANSAC);

    seg.setMaxIterations(this->get_parameter("cyl_max_iterations").as_int());
    seg.setDistanceThreshold(this->get_parameter("cyl_distance_threshold").as_double());
    seg.setNormalDistanceWeight(this->get_parameter("cyl_normal_distance_weight").as_double());
    seg.setRadiusLimits(
      this->get_parameter("cyl_radius_min").as_double(),
      this->get_parameter("cyl_radius_max").as_double()
    );

    // vertical-ish constraint (tree trunks)
    if(this->get_parameter("cyl_use_axis_constraint").as_bool()){
      const double eps_deg = this->get_parameter("cyl_axis_eps_deg").as_double();
      const double eps = eps_deg * M_PI / 180.0;
      seg.setAxis(Eigen::Vector3f(0.f, 0.f, 1.f));
      seg.setEpsAngle((float)eps);
    }

    seg.setInputCloud(cloud);
    seg.setInputNormals(normals);
    seg.segment(inliers_out, coeff_out);

    const int min_inl = this->get_parameter("cyl_min_inliers").as_int();
    if((int)inliers_out.indices.size() < min_inl) return false;

    return true;
  }

  // ---------------------------
  // cloud callback
  // ---------------------------
  void cb_cloud(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
  {
    // ---- ROS msg -> PCL ----
    pcl::PointCloud<pcl::PointXYZ>::Ptr in(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::fromROSMsg(*msg, *in);

    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_filtered(new pcl::PointCloud<pcl::PointXYZ>);
    std::vector<int> nan_indices;
    pcl::removeNaNFromPointCloud(*in, *cloud_filtered, nan_indices);

    cloud_filtered = apply_roi_box(cloud_filtered);
    if(cloud_filtered->points.empty()){
      return;
    }

    // optional range filter
    double range_max = this->get_parameter("range_max").as_double();
    if(range_max > 0.0){
      pcl::PointCloud<pcl::PointXYZ>::Ptr ranged(new pcl::PointCloud<pcl::PointXYZ>);
      ranged->points.reserve(cloud_filtered->points.size());
      for(const auto& p : cloud_filtered->points){
        double r = std::sqrt((double)p.x*p.x + (double)p.y*p.y);
        if(r <= range_max){
          ranged->points.push_back(p);
        }
      }
      ranged->width = (uint32_t)ranged->points.size();
      ranged->height = 1;
      ranged->is_dense = true;
      cloud_filtered = ranged;
    }

    // downsample single frame
    double short_voxel = this->get_parameter("short_voxel").as_double();
    pcl::PointCloud<pcl::PointXYZ>::Ptr down = voxel_downsample(cloud_filtered, short_voxel);

    rclcpp::Time stamp(msg->header.stamp);

    // push into short buffer
    TimeCloud tc;
    tc.stamp = stamp;
    tc.cloud = down;
    short_buffer_.push_back(tc);

    // pop old
    double short_window = this->get_parameter("short_window").as_double();
    pop_old(short_buffer_, stamp, short_window);

    // build merged short cloud
    pcl::PointCloud<pcl::PointXYZ>::Ptr short_merged = build_map(short_buffer_);
    pcl::PointCloud<pcl::PointXYZ>::Ptr short_cloud  = voxel_downsample(short_merged, short_voxel);

    if(short_cloud->points.size() < 200){
      return;
    }

    // optional publish raw short cloud
    bool pub_raw = this->get_parameter("publish_raw_short_cloud").as_bool();
    if(pub_raw){
      sensor_msgs::msg::PointCloud2 out_raw;
      pcl::toROSMsg(*short_cloud, out_raw);
      out_raw.header = msg->header;
      pub_short_cloud_->publish(out_raw);
    }

    // clustering
    std::vector<pcl::PointIndices> clusters;
    euclidean_cluster(short_cloud, clusters);

    // label array
    std::vector<int> label(short_cloud->points.size(), -1);
    for(int cid = 0; cid < (int)clusters.size(); ++cid){
      for(int idx : clusters[cid].indices){
        if(idx >= 0 && idx < (int)label.size()){
          label[idx] = cid;
        }
      }
    }

    // ---------------------------
    // weed + cylinder decision per cluster
    // ---------------------------
    std::vector<bool> is_weed_cluster(clusters.size(), false);
    std::vector<bool> is_cyl_cluster(clusters.size(), false);
    std::vector<pcl::PointIndices> cyl_inliers(clusters.size());
    std::vector<pcl::ModelCoefficients> cyl_coeffs(clusters.size());

    // thresholds for weed
    const double bot_ratio     = this->get_parameter("bot_ratio").as_double();
    const double mid_lo_ratio  = this->get_parameter("mid_lo_ratio").as_double();
    const double mid_hi_ratio  = this->get_parameter("mid_hi_ratio").as_double();
    const double top_ratio     = this->get_parameter("top_ratio").as_double(); (void)top_ratio;
    const double min_h         = this->get_parameter("min_h").as_double();
    const double mid_ratio_max = this->get_parameter("mid_ratio_max").as_double();

    // percentile + histogram params
    double h_percentile = this->get_parameter("h_percentile").as_double();
    if(h_percentile < 0.50)  h_percentile = 0.50;
    if(h_percentile > 0.999) h_percentile = 0.999;

    int nbin = this->get_parameter("height_nbin").as_int();
    nbin = std::max(3, std::min(50, nbin));

    const double peak_ratio_min  = this->get_parameter("peak_ratio_min").as_double();
    const double peak_center_min = this->get_parameter("peak_center_min").as_double();

    // per cluster
    for(int cid = 0; cid < (int)clusters.size(); ++cid)
    {
      const auto& idxs = clusters[cid].indices;
      if((int)idxs.size() < 30) continue;

      // ---- build cluster cloud for cylinder fitting ----
      pcl::PointCloud<pcl::PointXYZ>::Ptr ccloud(new pcl::PointCloud<pcl::PointXYZ>);
      ccloud->points.reserve(idxs.size());
      for(int i : idxs){
        ccloud->points.push_back(short_cloud->points[i]);
      }
      ccloud->width = (uint32_t)ccloud->points.size();
      ccloud->height = 1;
      ccloud->is_dense = true;

      // ---- cylinder detection (OBSTACLE PRIORITY) ----
      {
        pcl::PointIndices inl;
        pcl::ModelCoefficients coef;
        bool ok = detect_cylinder_cluster(ccloud, inl, coef);
        if(ok){
          is_cyl_cluster[cid] = true;
          cyl_inliers[cid] = inl;
          cyl_coeffs[cid]  = coef;
          // NOTE: even if it's weed-like, cylinder wins -> obstacle
          // we still compute weed below or skip (skip for speed)
          // continue;  // uncomment to skip weed calc for cylinder clusters
        }
      }

      // ---- weed decision ----
      // 1) gather zrel to compute h = percentile(zrel)
      std::vector<double> zrels;
      zrels.reserve(idxs.size());

      for(int i : idxs){
        const auto& p = short_cloud->points[i];
        float gz;
        if(!lookup_ground_z((double)p.x, (double)p.y, gz)) continue;

        double zrel = (double)p.z - (double)gz;
        if(!std::isfinite(zrel)) continue;
        if(zrel < 0.0) zrel = 0.0;

        zrels.push_back(zrel);
      }

      if((int)zrels.size() < 20) continue;

      int kth = (int)std::floor(h_percentile * (double)(zrels.size() - 1));
      kth = std::max(0, std::min((int)zrels.size()-1, kth));
      std::nth_element(zrels.begin(), zrels.begin() + kth, zrels.end());
      double h = zrels[kth];

      if(!std::isfinite(h) || h < min_h) continue;

      // 2) height histogram + mid ratio
      std::vector<int> hist(nbin, 0);
      const double dz = h / (double)nbin;
      if(dz <= 1e-6) continue;

      int cnt_mid = 0;
      int cnt_all = 0;

      for(int i : idxs){
        const auto& p = short_cloud->points[i];
        float gz;
        if(!lookup_ground_z((double)p.x, (double)p.y, gz)) continue;

        double zrel = (double)p.z - (double)gz;
        if(!std::isfinite(zrel)) continue;
        if(zrel < 0.0) zrel = 0.0;
        if(zrel > h) zrel = h;

        int k = (int)std::floor(zrel / dz);
        if(k < 0) k = 0;
        if(k >= nbin) k = nbin - 1;
        hist[k]++;

        double t = zrel / h;
        if(t >= mid_lo_ratio && t <= mid_hi_ratio){
          cnt_mid++;
        }
        cnt_all++;
      }

      if(cnt_all < 20) continue;

      double mid_ratio_pts = (double)cnt_mid / (double)cnt_all;

      // 3) peak metrics
      int peak = 0;
      int peak_bin = 0;
      for(int k = 0; k < nbin; ++k){
        if(hist[k] > peak){
          peak = hist[k];
          peak_bin = k;
        }
      }

      double peak_ratio  = (double)peak / (double)cnt_all;
      double peak_center = ((double)peak_bin + 0.5) / (double)nbin;

      // 4) weed rule
      bool weed = false;
      if( mid_ratio_pts < mid_ratio_max &&
          peak_ratio  >= peak_ratio_min &&
          peak_center >= peak_center_min )
      {
        weed = true;
      }

      is_weed_cluster[cid] = weed;
    }

    // ---------------------------
    // colorize points (OBSTACLE=cylinder first)
    // ---------------------------
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr colored(new pcl::PointCloud<pcl::PointXYZRGB>);
    colored->points.reserve(short_cloud->points.size());

    for(int i = 0; i < (int)short_cloud->points.size(); ++i){
      const auto& p = short_cloud->points[i];
      pcl::PointXYZRGB q;
      q.x = p.x; q.y = p.y; q.z = p.z;

      int cid = label[i];
      if(cid < 0){
        // non-cluster: gray
        q.r = 200; q.g = 200; q.b = 200;
      }else{
        if(is_cyl_cluster[cid]){
          // OBSTACLE (cylinder): green (highest priority)
          q.r = 0; q.g = 255; q.b = 0;
        }else if(is_weed_cluster[cid]){
          // WEED: red
          q.r = 255; q.g = 0; q.b = 0;
        }else{
          // NOT weed: white
          q.r = 255; q.g = 255; q.b = 255;
        }
      }
      colored->points.push_back(q);
    }

    colored->width  = (uint32_t)colored->points.size();
    colored->height = 1;
    colored->is_dense = true;

    sensor_msgs::msg::PointCloud2 out;
    pcl::toROSMsg(*colored, out);
    out.header = msg->header;
    pub_weed_colored_->publish(out);

    // ---------------------------
    // publish cluster-colored cloud (by cluster id)
    // ---------------------------
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr cluster_colored(new pcl::PointCloud<pcl::PointXYZRGB>);
    cluster_colored->points.reserve(short_cloud->points.size());

    for(int i = 0; i < (int)short_cloud->points.size(); ++i)
    {
      const auto& p = short_cloud->points[i];
      pcl::PointXYZRGB q;
      q.x = p.x; q.y = p.y; q.z = p.z;

      int cid = label[i];
      if(cid < 0){
        q.r = 160; q.g = 160; q.b = 160;  // non-cluster
      }else{
        uint8_t r,g,b;
        color_from_id(cid, r, g, b);
        q.r = r; q.g = g; q.b = b;
      }
      cluster_colored->points.push_back(q);
    }
    cluster_colored->width  = (uint32_t)cluster_colored->points.size();
    cluster_colored->height = 1;
    cluster_colored->is_dense = true;

    sensor_msgs::msg::PointCloud2 out_cluster;
    pcl::toROSMsg(*cluster_colored, out_cluster);
    out_cluster.header = msg->header;
    pub_cluster_colored_->publish(out_cluster);

    // ---------------------------
    // publish weed-only points (EXCLUDING cylinder clusters)
    // ---------------------------
    pcl::PointCloud<pcl::PointXYZ>::Ptr weed_points(new pcl::PointCloud<pcl::PointXYZ>);
    weed_points->points.reserve(short_cloud->points.size());

    for(int i = 0; i < (int)short_cloud->points.size(); ++i){
      int cid = label[i];
      if(cid < 0) continue;
      if(is_cyl_cluster[cid]) continue;        // cylinder wins: not weed output
      if(!is_weed_cluster[cid]) continue;

      weed_points->points.push_back(short_cloud->points[i]);
    }

    weed_points->width  = (uint32_t)weed_points->points.size();
    weed_points->height = 1;
    weed_points->is_dense = true;

    sensor_msgs::msg::PointCloud2 out_weed;
    pcl::toROSMsg(*weed_points, out_weed);
    out_weed.header = msg->header;
    pub_weed_points_->publish(out_weed);

    // ---------------------------
    // publish trunk/cylinder inlier points (obstacle)
    //   NOTE: cyl_inliers are LOCAL indices in ccloud, so map back via idxs[]
    // ---------------------------
    pcl::PointCloud<pcl::PointXYZ>::Ptr trunk_points(new pcl::PointCloud<pcl::PointXYZ>);
    trunk_points->points.reserve(short_cloud->points.size());

    for(int cid = 0; cid < (int)clusters.size(); ++cid){
      if(!is_cyl_cluster[cid]) continue;

      const auto& idxs = clusters[cid].indices;       // short_cloud indices
      const auto& inl  = cyl_inliers[cid].indices;    // local indices in ccloud

      for(int j : inl){
        if(j < 0 || j >= (int)idxs.size()) continue;
        int gi = idxs[j];
        if(gi < 0 || gi >= (int)short_cloud->points.size()) continue;
        trunk_points->points.push_back(short_cloud->points[gi]);
      }
    }

    trunk_points->width  = (uint32_t)trunk_points->points.size();
    trunk_points->height = 1;
    trunk_points->is_dense = true;

    sensor_msgs::msg::PointCloud2 out_trunk;
    pcl::toROSMsg(*trunk_points, out_trunk);
    out_trunk.header = msg->header;
    pub_trunk_points_->publish(out_trunk);

    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
      "short pts=%zu clusters=%zu weed=%zu cyl(obstacle)=%zu ground_map=%d",
      short_cloud->points.size(), clusters.size(),
      std::count(is_weed_cluster.begin(), is_weed_cluster.end(), true),
      std::count(is_cyl_cluster.begin(), is_cyl_cluster.end(), true),
      (int)has_ground_map_);
  }

  // ---------- helpers ----------
  static void pop_old(std::deque<TimeCloud>& buf, const rclcpp::Time& now, double window)
  {
    while(!buf.empty()){
      double dt = (now - buf.front().stamp).seconds();
      if(dt <= window) break;
      buf.pop_front();
    }
  }

  static pcl::PointCloud<pcl::PointXYZ>::Ptr build_map(const std::deque<TimeCloud>& buf)
  {
    pcl::PointCloud<pcl::PointXYZ>::Ptr merged(new pcl::PointCloud<pcl::PointXYZ>);
    for(const auto& tc : buf){
      *merged += *(tc.cloud);
    }
    merged->width = (uint32_t)merged->points.size();
    merged->height = 1;
    merged->is_dense = true;
    return merged;
  }

  static pcl::PointCloud<pcl::PointXYZ>::Ptr voxel_downsample(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& input, double vx)
  {
    pcl::VoxelGrid<pcl::PointXYZ> voxel;
    voxel.setInputCloud(input);
    voxel.setLeafSize((float)vx, (float)vx, (float)vx);
    pcl::PointCloud<pcl::PointXYZ>::Ptr out(new pcl::PointCloud<pcl::PointXYZ>);
    voxel.filter(*out);
    return out;
  }

  void euclidean_cluster(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    std::vector<pcl::PointIndices>& cluster_indices)
  {
    cluster_indices.clear();

    const double tol = this->get_parameter("cluster_tolerance").as_double();
    const int min_sz = this->get_parameter("min_cluster_size").as_int();
    const int max_sz = this->get_parameter("max_cluster_size").as_int();

    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
    tree->setInputCloud(cloud);

    pcl::EuclideanClusterExtraction<pcl::PointXYZ> ec;
    ec.setClusterTolerance(tol);
    ec.setMinClusterSize(min_sz);
    ec.setMaxClusterSize(max_sz);
    ec.setSearchMethod(tree);
    ec.setInputCloud(cloud);
    ec.extract(cluster_indices);
  }

  pcl::PointCloud<pcl::PointXYZ>::Ptr apply_roi_box(const pcl::PointCloud<pcl::PointXYZ>::Ptr& in)
  {
    if(!this->get_parameter("use_roi").as_bool()){
      return in;
    }

    const double xmin = this->get_parameter("roi_x_min").as_double();
    const double xmax = this->get_parameter("roi_x_max").as_double();
    const double ymin = this->get_parameter("roi_y_min").as_double();
    const double ymax = this->get_parameter("roi_y_max").as_double();

    pcl::PointCloud<pcl::PointXYZ>::Ptr out(new pcl::PointCloud<pcl::PointXYZ>);
    out->points.reserve(in->points.size());

    for(const auto& p : in->points){
      if(!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
      if(p.x < xmin || p.x > xmax) continue;
      if(p.y < ymin || p.y > ymax) continue;
      out->points.push_back(p);
    }

    out->width = (uint32_t)out->points.size();
    out->height = 1;
    out->is_dense = true;
    return out;
  }

private:
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_cloud_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_ground_;

  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_weed_colored_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_short_cloud_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_cluster_colored_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_weed_points_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_trunk_points_;

  std::deque<TimeCloud> short_buffer_;

  // ground map (20cm)
  std::unordered_map<uint64_t, float> ground_map_;
  bool has_ground_map_ = false;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<WeedNode>());
  rclcpp::shutdown();
  return 0;
}
