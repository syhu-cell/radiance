/* r3d_fp8_layout.cpp -- libr3d's FP8 / I8 / HC weight layout hooks.
 * The shared host implementation lives in kernelcommon/rad_gpu_fp8_layout.h and is written for a
 * library whose helper prefix and namespace prefix agree; libr3d names its helpers r3d_* and its
 * fp8 / hc8 namespaces r3dh_*, so the namespaces are aliased onto the shared prefix here. */
#include "r3d_plugin.h"
#include "r3dh_args.h"
#include "r3dh_fp8_frag.h"
#include "r3dh_fp8_lm.h"
#include "r3dh_hc_fp8.h"
#include "r3dh_enc.h"

namespace r3d_fp8 = r3dh_fp8;
namespace r3d_hc8 = r3dh_hc8;
namespace r3d_enc = r3dh_enc;
/* libr3d names this one R3DH_I8_GROUP_WIDE; the shared header asks for the R3D spelling. */
enum { R3D_I8_GROUP_WIDE = R3DH_I8_GROUP_WIDE };

#define RAD_FP8L_PFX    r3d
#define RAD_FP8L_UPFX   R3D
#define RAD_FP8L_IS_R4D 0

/* The generated hooks are given the engine's weight-refusal probes, which call them for weights
 * that are not these rows' own: guard every entry before the generated body reads a plane. */
#define r3d_rad_layout_hc_e4m3      gen_layout_hc_e4m3
#define r3d_rad_relayout_hc_e4m3    gen_relayout_hc_e4m3
#define r3d_rad_unrelayout_hc_e4m3  gen_unrelayout_hc_e4m3
#define r3d_rad_layout_mtp_e4m3     gen_layout_mtp_e4m3
#define r3d_rad_relayout_mtp_e4m3   gen_relayout_mtp_e4m3
#define r3d_rad_unrelayout_mtp_e4m3 gen_unrelayout_mtp_e4m3

#include "rad_gpu_fp8_layout.h"

#undef r3d_rad_layout_hc_e4m3
#undef r3d_rad_relayout_hc_e4m3
#undef r3d_rad_unrelayout_hc_e4m3
#undef r3d_rad_layout_mtp_e4m3
#undef r3d_rad_relayout_mtp_e4m3
#undef r3d_rad_unrelayout_mtp_e4m3

namespace {
/* The declaration phase hands the planes their geometry with no bytes, so only the count is
 * checked here; the generated hook validates roles, dtypes and extents. */
inline bool planes_ready(const RadTensor* pl, int n) { return pl && n >= 2; }
}  /* namespace */

extern "C" int r3d_rad_layout_hc_e4m3(const RadParam* p, int n_p, int operand,
                                      const RadEncoding* enc, const int* sel,
                                      const RadTensor* pl, int n, RadLayout* out) {
    if (!enc || !sel || !planes_ready(pl, n)) return RAD_E_UNSUPPORTED;
    return gen_layout_hc_e4m3(p, n_p, operand, enc, sel, pl, n, out);
}

extern "C" int r3d_rad_relayout_hc_e4m3(const RadParam* p, int n_p, int operand,
                                        const RadEncoding* enc, const int* sel,
                                        const RadTensor* pl, int n, void* dst, int64_t dst_bytes) {
    if (!enc || !sel || !planes_ready(pl, n) || !dst) return RAD_E_UNSUPPORTED;
    return gen_relayout_hc_e4m3(p, n_p, operand, enc, sel, pl, n, dst, dst_bytes);
}

extern "C" int r3d_rad_layout_mtp_e4m3(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel,
                                       const RadTensor* pl, int n, RadLayout* out) {
    if (!enc || !sel || !planes_ready(pl, n)) return RAD_E_UNSUPPORTED;
    return gen_layout_mtp_e4m3(p, n_p, operand, enc, sel, pl, n, out);
}

extern "C" int r3d_rad_relayout_mtp_e4m3(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, void* dst, int64_t dst_bytes) {
    if (!enc || !sel || !planes_ready(pl, n) || !dst) return RAD_E_UNSUPPORTED;
    return gen_relayout_mtp_e4m3(p, n_p, operand, enc, sel, pl, n, dst, dst_bytes);
}
