/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

/*
 * OpenCorr CPU reference CLI wrapper — supports square & rectangular subsets and 1st/2nd order ICGN.
 * Usage: opencorr_cli <ref_image> <tar_image> <subset_radius> <grid_space> <output_csv>
 *        [--subset-size S|WxH] [--subset-radius R|Rx,Ry] [--shape-order 1|2] [--line y1,y2] [--threads N]
 */

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <omp.h>

#include "opencorr.h"
#if defined(OPENCORR_HAS_FFTCC2D_RECT_CPU)
#include "fftcc2d_rect_cpu.h"
#endif

using namespace opencorr;
using namespace std;

namespace {

bool parsePositiveInt(const string& s, int& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  long v = strtol(s.c_str(), &end, 10);
  if (end == s.c_str() || *end != '\0' || v < 1 || v > numeric_limits<int>::max()) return false;
  out = static_cast<int>(v);
  return true;
}

bool parseSubsetRadiusSpec(const string& s, int& rx, int& ry) {
  auto comma = s.find(',');
  if (comma == string::npos) {
    if (!parsePositiveInt(s, rx)) return false;
    ry = rx;
    return true;
  }
  if (s.find(',', comma + 1) != string::npos) return false;
  return parsePositiveInt(s.substr(0, comma), rx) && parsePositiveInt(s.substr(comma + 1), ry);
}

bool parseSubsetSizeSpec(const string& s, int& rx, int& ry) {
  auto sep = s.find_first_of("xX");
  int w = 0, h = 0;
  if (sep == string::npos) {
    if (!parsePositiveInt(s, w) || w < 3 || (w % 2) == 0) return false;
    h = w;
  } else {
    if (s.find_first_of("xX", sep + 1) != string::npos) return false;
    if (!parsePositiveInt(s.substr(0, sep), w) || !parsePositiveInt(s.substr(sep + 1), h)) return false;
    if (w < 3 || (w % 2) == 0 || h < 3 || (h % 2) == 0) return false;
  }
  rx = (w - 1) / 2;
  ry = (h - 1) / 2;
  return true;
}

void printCpuUsage() {
  cerr << "Usage: opencorr_cli <ref_image> <tar_image> <subset_radius> <grid_space> <output_csv>" << endl;
  cerr << "       [--subset-size S|WxH] [--subset-radius R|Rx,Ry] [--shape-order 1|2]" << endl;
  cerr << "       [--line y1,y2] [--threads N]" << endl;
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc < 6) {
        printCpuUsage();
        return 1;
    }

    string ref_path = argv[1];
    string tar_path = argv[2];
    int subset_rx = 0;
    int subset_ry = 0;
    if (!parseSubsetRadiusSpec(argv[3], subset_rx, subset_ry)) {
        cerr << "Error: invalid subset_radius '" << argv[3] << "'" << endl;
        return 1;
    }
    int grid_space = atoi(argv[4]);
    string output_path = argv[5];
    if (grid_space < 1) {
        cerr << "Error: grid_space must be >= 1" << endl;
        return 1;
    }

    int num_threads = omp_get_num_procs() - 1;
    if (num_threads < 1) num_threads = 1;
    int shape_order = 1;
    vector<int> line_ys;

    for (int i = 6; i < argc; i++) {
        string arg = argv[i];
        if (arg == "--line") {
            if (i + 1 >= argc) {
                cerr << "Error: --line requires a comma-separated list of row indices" << endl;
                return 1;
            }
            string val = argv[++i];
            stringstream ss(val);
            string token;
            while (getline(ss, token, ',')) {
                line_ys.push_back(atoi(token.c_str()));
            }
        } else if (arg == "--threads") {
            if (i + 1 >= argc) {
                cerr << "Error: --threads requires an integer value" << endl;
                return 1;
            }
            num_threads = atoi(argv[++i]);
        } else if (arg == "--subset-size") {
            if (i + 1 >= argc || !parseSubsetSizeSpec(argv[++i], subset_rx, subset_ry)) {
                cerr << "Error: --subset-size expects odd integer S or WxH (>= 3)" << endl;
                return 2;
            }
        } else if (arg == "--subset-radius") {
            if (i + 1 >= argc || !parseSubsetRadiusSpec(argv[++i], subset_rx, subset_ry)) {
                cerr << "Error: --subset-radius expects integer R or Rx,Ry (>= 1)" << endl;
                return 2;
            }
        } else if (arg == "--shape-order") {
            if (i + 1 >= argc) {
                cerr << "Error: --shape-order requires 1 or 2" << endl;
                return 2;
            }
            string val = argv[++i];
            if (val == "1") shape_order = 1;
            else if (val == "2") shape_order = 2;
            else {
                cerr << "Error: --shape-order must be 1 or 2, got '" << val << "'" << endl;
                return 2;
            }
        } else {
            cerr << "Error: unrecognized option '" << arg << "'." << endl;
            cerr << "Hint: opencorr_cli_cpu is the 8-bit upstream reference CLI; "
                 << "use opencorr_cli_cuda_mvp (CUDA or cpu-only build) for high-bit-depth "
                 << "(--input-depth/--input-align) and extended options." << endl;
            printCpuUsage();
            return 1;
        }
    }

    Image2D ref_img(ref_path);
    Image2D tar_img(tar_path);
    int img_w = ref_img.width;
    int img_h = ref_img.height;
    if (tar_img.width != img_w || tar_img.height != img_h) {
        cerr << "Error: reference and target image sizes must match: reference " << img_w << "x" << img_h
             << ", " << tar_path << " " << tar_img.width << "x" << tar_img.height << endl;
        return 1;
    }

    cerr << "Image size: " << img_w << " x " << img_h << endl;
    cerr << "Subset radius: " << subset_rx << " x " << subset_ry << ", grid space: " << grid_space
         << ", shape order: " << shape_order << endl;
    cerr << "Threads: " << num_threads << endl;

    omp_set_num_threads(num_threads);

    vector<POI2D> poi_queue;
    int margin_x = subset_rx + 1;
    int margin_y = subset_ry + 1;

    if (!line_ys.empty()) {
        for (int y : line_ys) {
            if (y < margin_y || y >= img_h - margin_y) {
                cerr << "Warning: line y=" << y << " too close to edge, skipping" << endl;
                continue;
            }
            for (int x = margin_x; x < img_w - margin_x; x += grid_space) {
                Point2D pt((float)x, (float)y);
                POI2D poi(pt);
                poi_queue.push_back(poi);
            }
            cerr << "Line y=" << y << ": added POIs from x=" << margin_x << " to x=" << (img_w - margin_x - 1) << endl;
        }
    } else {
        for (int y = margin_y; y < img_h - margin_y; y += grid_space) {
            for (int x = margin_x; x < img_w - margin_x; x += grid_space) {
                Point2D pt((float)x, (float)y);
                POI2D poi(pt);
                poi_queue.push_back(poi);
            }
        }
    }

    cerr << "Total POIs: " << poi_queue.size() << endl;

    if (poi_queue.empty()) {
        cerr << "Error: no POIs generated" << endl;
        return 1;
    }

    double t0 = omp_get_wtime();
    if (subset_rx != subset_ry) {
#if defined(OPENCORR_HAS_FFTCC2D_RECT_CPU)
        FFTCC2DRectCpu fftcc_rect(subset_rx, subset_ry, num_threads);
        fftcc_rect.setImages(ref_img, tar_img);
        fftcc_rect.compute(poi_queue);
#else
        cerr << "Error: rectangular subset CPU FFTCC requires FFTCC2DRectCpu (merge M3 cuda1 branch)" << endl;
        return 2;
#endif
    } else {
        FFTCC2D fftcc(subset_rx, subset_ry, num_threads);
        fftcc.setImages(ref_img, tar_img);
        fftcc.compute(poi_queue);
    }
    double t1 = omp_get_wtime();
    cerr << "FFTCC: " << (t1 - t0) << " sec" << endl;

    int max_iteration = 10;
    float max_deformation_norm = 0.001f;
    if (shape_order == 2) {
        ICGN2D2 icgn2(subset_rx, subset_ry, max_deformation_norm, max_iteration, num_threads);
        icgn2.setImages(ref_img, tar_img);
        icgn2.prepare();
        icgn2.compute(poi_queue);
    } else {
        ICGN2D1 icgn1(subset_rx, subset_ry, max_deformation_norm, max_iteration, num_threads);
        icgn1.setImages(ref_img, tar_img);
        icgn1.prepare();
        icgn1.compute(poi_queue);
    }
    double t2 = omp_get_wtime();
    cerr << "ICGN" << shape_order << ": " << (t2 - t1) << " sec" << endl;

    ofstream out(output_path);
    if (!out.is_open()) {
        cerr << "Error: cannot open output file " << output_path << endl;
        return 1;
    }

    if (shape_order == 2) {
        out << "x,y,u,ux,uy,uxx,uxy,uyy,v,vx,vy,vxx,vxy,vyy,zncc" << endl;
        for (const auto& poi : poi_queue) {
            out << poi.x << "," << poi.y;
            for (int k = 0; k < 12; ++k) out << "," << poi.deformation.p[k];
            out << "," << poi.result.zncc << endl;
            if (!out) break;
        }
    } else {
        out << "x,y,u,v,zncc" << endl;
        for (const auto& poi : poi_queue) {
            out << poi.x << "," << poi.y << ","
                << poi.deformation.u << "," << poi.deformation.v << ","
                << poi.result.zncc << endl;
            if (!out) break;
        }
    }
    out.flush();
    out.close();
    if (!out.good()) {
        cerr << "Error: failed to write output file " << output_path << endl;
        return 1;
    }

    cerr << "Results saved to " << output_path << endl;
    cerr << "Total time: " << (t2 - t0) << " sec" << endl;
    return 0;
}
