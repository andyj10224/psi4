/*
 * @BEGIN LICENSE
 *
 * Psi4: an open-source quantum chemistry software package
 *
 * Copyright (c) 2007-2026 The Psi4 Developers.
 *
 * The copyrights for code used from other parties are included in
 * the corresponding files.
 *
 * This file is part of Psi4.
 *
 * Psi4 is free software; you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, version 3.
 *
 * Psi4 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License along
 * with Psi4; if not, write to the Free Software Foundation, Inc.,
 * 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * @END LICENSE
 */

#include "sparse.h"

#include "psi4/libpsi4util/exception.h"

#include <algorithm>
#include <cstring>
#include <iterator>

namespace psi {

std::vector<int> merge_lists(const std::vector<int>& l1, const std::vector<int>& l2) {
    std::vector<int> l12;
    l12.reserve(l1.size() + l2.size());
    std::set_union(l1.begin(), l1.end(), l2.begin(), l2.end(), std::back_inserter(l12));
    return l12;
}

std::vector<int> index_list(const std::vector<int>& l1, const std::vector<int>& l2) {
    /* This function takes two sorted lists, such that l2 is a subset of l1,
     * and finds the indices of the elements of l1 that correspond to the elements of l2.
     */
    std::vector<int> lsub;
    lsub.reserve(l2.size());
    size_t i1 = 0;
    for (const int value : l2) {
        while (i1 < l1.size() && l1[i1] != value) ++i1;
        if (i1 == l1.size()) {
            throw PSIEXCEPTION("Index List error! Check that l2 is a subset of l1, and both lists are sorted!");
        }
        lsub.push_back(i1++);
    }
    return lsub;
}

std::vector<int> contract_lists(const std::vector<int>& y, const SparseMap& A_to_y) {
    // TODO: runtime is proportional to A_to_y size (system size, O(N))
    // could maybe reduce to &y size (domain size, O(1)), probably doesn't matter
    std::vector<int> yA;
    size_t y_ind = 0;
    for (const auto& block : A_to_y) {
        if (y_ind == y.size()) break;
        const size_t first = y_ind;
        for (const int y_val : block) {
            if (y_ind < y.size() && y[y_ind] == y_val) ++y_ind;
        }
        if (first != y_ind) yA.insert(yA.end(), block.begin(), block.end());
    }
    return yA;
}

std::vector<int> block_list(const std::vector<int>& x_list, const std::vector<int>& x_to_y_map) {
    std::vector<int> y_list;
    for (const int x : x_list) {
        const int y = x_to_y_map[x];
        if (y_list.empty() || y_list.back() != y) y_list.push_back(y);
    }
    return y_list;
}

SparseMap invert_map(const SparseMap& x_to_y, int ny) {
    SparseMap y_to_x(ny);
    for (size_t x = 0; x < x_to_y.size(); ++x) {
        for (const int y : x_to_y[x]) y_to_x[y].push_back(x);
    }
    return y_to_x;
}

SparseMap chain_maps(const SparseMap& x_to_y, const SparseMap& y_to_z) {
    const int nx = x_to_y.size();
    SparseMap x_to_z(nx);
#pragma omp parallel for schedule(static)
    for (int x = 0; x < nx; ++x) {
        auto& zs = x_to_z[x];
        for (const int y : x_to_y[x]) {
            zs.insert(zs.end(), y_to_z[y].begin(), y_to_z[y].end());
        }
        std::sort(zs.begin(), zs.end());
        zs.erase(std::unique(zs.begin(), zs.end()), zs.end());
    }
    return x_to_z;
}

SparseMap extend_maps(const SparseMap& x_to_y, const std::vector<std::pair<int, int>>& xpairs) {
    SparseMap xext_to_y(x_to_y.size());
    for (const auto& [x1, x2] : xpairs) {
        xext_to_y[x1] = merge_lists(xext_to_y[x1], x_to_y[x2]);
    }
    return xext_to_y;
}

einsums::Tensor<double, 2> subtensor_rows(const einsums::Tensor<double, 2>& mat, const std::vector<int>& row_inds) {
    const size_t nrows = row_inds.size();
    const size_t ncols = mat.dim(1);
    einsums::Tensor<double, 2> out(mat.name(), nrows, ncols);
    if (nrows == 0 || ncols == 0) return out;
    const double* src = mat.data();
    double* dst = out.data();
    const size_t row_bytes = ncols * sizeof(double);
    for (size_t r = 0; r < nrows; ++r) {
        ::memcpy(dst + r * ncols, src + static_cast<size_t>(row_inds[r]) * ncols, row_bytes);
    }
    return out;
}

einsums::Tensor<double, 2> subtensor_cols(const einsums::Tensor<double, 2>& mat, const std::vector<int>& col_inds) {
    const size_t nrows = mat.dim(0);
    const size_t ncols_old = mat.dim(1);
    const size_t ncols = col_inds.size();
    einsums::Tensor<double, 2> out(mat.name(), nrows, ncols);
    if (nrows == 0 || ncols == 0) return out;
    const double* src = mat.data();
    double* dst = out.data();
    for (size_t r = 0; r < nrows; ++r) {
        const double* src_row = src + r * ncols_old;
        double* dst_row = dst + r * ncols;
        for (size_t c = 0; c < ncols; ++c) {
            dst_row[c] = src_row[col_inds[c]];
        }
    }
    return out;
}

einsums::Tensor<double, 2> subtensor_rows_and_cols(const einsums::Tensor<double, 2>& mat,
                                                   const std::vector<int>& row_inds,
                                                   const std::vector<int>& col_inds) {
    const size_t nrows = row_inds.size();
    const size_t ncols = col_inds.size();
    const size_t ncols_old = mat.dim(1);
    einsums::Tensor<double, 2> out(mat.name(), nrows, ncols);
    if (nrows == 0 || ncols == 0) return out;
    const double* src = mat.data();
    double* dst = out.data();
    for (size_t r = 0; r < nrows; ++r) {
        const double* src_row = src + static_cast<size_t>(row_inds[r]) * ncols_old;
        double* dst_row = dst + r * ncols;
        for (size_t c = 0; c < ncols; ++c) {
            dst_row[c] = src_row[col_inds[c]];
        }
    }
    return out;
}

} // namespace psi

