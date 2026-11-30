// Copyright 2026-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include "quantized_graph_entity.h"
#include "quantized_graph_index.h"
#include "quantized_graph_integer_center.h"
#include "quantized_graph_query.h"

namespace zvec::core {

bool IntegerCenter::quantize_query(const float *q, const float *mean, size_t n,
                                   Query &out) {
  out.codes.resize(n);
  constexpr int maximum_code = 32767;

  const size_t blocks = n / 16;
  __m512 maximum_vector = _mm512_setzero_ps();

  for (size_t block = 0; block < blocks; ++block) {
    const size_t j = block * 16;
    const __m512 r =
        _mm512_sub_ps(_mm512_loadu_ps(q + j), _mm512_loadu_ps(mean + j));
    const __m512 magnitude = _mm512_castsi512_ps(_mm512_andnot_si512(
        _mm512_set1_epi32(int32_t(0x80000000u)), _mm512_castps_si512(r)));
    maximum_vector = _mm512_max_ps(maximum_vector, magnitude);
  }

  float maximum = _mm512_reduce_max_ps(maximum_vector);
  for (size_t j = blocks * 16; j < n; ++j)
    maximum = std::max(maximum, std::abs(q[j] - mean[j]));

  out.scale = maximum / float(maximum_code);
  if (!std::isfinite(out.scale)) return false;

  const __m512 inverse = _mm512_set1_ps(out.scale > 0 ? 1.f / out.scale : 0.f);
  const __m512d scale = _mm512_set1_pd(out.scale);
  __m512d norm_acc = _mm512_setzero_pd(), mean_acc = _mm512_setzero_pd(),
          residual_acc = _mm512_setzero_pd(), coded_acc = _mm512_setzero_pd(),
          error_acc = _mm512_setzero_pd();
  __m512i sum_acc = _mm512_setzero_si512();

  for (size_t block = 0; block < blocks; ++block) {
    const size_t j = block * 16;
    const __m512 r32 =
        _mm512_sub_ps(_mm512_loadu_ps(q + j), _mm512_loadu_ps(mean + j));
    __m512i k =
        _mm512_cvt_roundps_epi32(_mm512_mul_ps(r32, inverse),
                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    k = _mm512_max_epi32(_mm512_set1_epi32(-maximum_code),
                         _mm512_min_epi32(_mm512_set1_epi32(maximum_code), k));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(out.codes.data() + j),
                        _mm512_cvtsepi32_epi16(k));
    sum_acc = _mm512_add_epi32(sum_acc, k);

    alignas(64) int32_t unpacked[16];
    _mm512_store_si512(unpacked, k);

    for (size_t half = 0; half < 2; ++half) {
      const size_t h = j + half * 8;
      const __m512d q64 = _mm512_cvtps_pd(_mm256_loadu_ps(q + h));
      const __m512d m64 = _mm512_cvtps_pd(_mm256_loadu_ps(mean + h));
      const __m512d r = _mm512_sub_pd(q64, m64);
      const __m512d u = _mm512_mul_pd(
          scale, _mm512_cvtepi32_pd(_mm256_load_si256(
                     reinterpret_cast<const __m256i *>(unpacked + half * 8))));
      const __m512d error = _mm512_sub_pd(r, u);
      norm_acc = _mm512_fmadd_pd(q64, q64, norm_acc);
      mean_acc = _mm512_fmadd_pd(q64, m64, mean_acc);
      residual_acc = _mm512_fmadd_pd(r, r, residual_acc);
      coded_acc = _mm512_fmadd_pd(u, u, coded_acc);
      error_acc = _mm512_fmadd_pd(error, error, error_acc);
    }
  }

  double norm = _mm512_reduce_add_pd(norm_acc),
         residual = _mm512_reduce_add_pd(residual_acc),
         coded = _mm512_reduce_add_pd(coded_acc),
         error = _mm512_reduce_add_pd(error_acc);
  out.mean_dot = _mm512_reduce_add_pd(mean_acc);
  out.code_sum = _mm512_reduce_add_epi32(sum_acc);

  for (size_t j = blocks * 16; j < n; ++j) {
    const double r = double(q[j]) - mean[j];
    const double k = out.scale > 0 ? std::round(r / out.scale) : 0;
    const int code =
        int(std::clamp(k, -double(maximum_code), double(maximum_code)));
    out.codes[j] = int16_t(code);
    out.code_sum += code;
    const double u = double(out.scale) * code;
    error += (r - u) * (r - u);
    residual += r * r;
    coded += u * u;
    norm += double(q[j]) * q[j];
    out.mean_dot += double(q[j]) * mean[j];
  }

  out.error = upper_norm(error);
  out.residual_norm = upper_norm(residual);
  out.coded_norm = upper_norm(coded);
  out.norm = std::sqrt(norm) + 1e-12;
  return std::isfinite(out.norm) && std::isfinite(out.error) &&
         std::isfinite(out.mean_dot);
}

int QuantizedGraphIndex::search(uint32_t start,
                                const QuantizedGraphData &source,
                                QuantizedGraphQuery &context) const {
  return graph_.search(start, source, context);
}

}  // namespace zvec::core
