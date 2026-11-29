#!/usr/bin/env python3
"""Hand-edit variant v1 of the generated convolution twins of unet2 layers 7 and 9 (kernels 9 and 11).
Edit 1: the weight index is linear in k (the weight layout is [oc][ci][ky][kx]), so no decode of k.
Edit 2: the window offsets of the 9 taps of each pixel of the tile are computed once at the start of the kernel into shared memory,
        so the gather of one element is ci * plane + table[tap * W + pixel] with ci = k div 9 and tap = k mod 9."""
import re, sys

def transform(lines, name_old, name_new):
    t = "\n".join(lines)
    t = t.replace(name_old, name_new, 1)
    W = int(re.search(r"__ct_cc = mod\(__ct_e, (\d+)\)", t).group(1))
    nf = int(re.search(r"CuDynamicSharedArray\(Float64, (\d+)\)", t).group(1))
    # sources: first (upsampled) and second
    s1 = re.search(r"= (\w+)\[\(\(\(\(div\(__ct_kf - 1, 9\) \+ 1\) - 1\) \* (\w+) \+ \(div\(min\(max\(\(py(\d+) \+ \(mod\(div\(__ct_kf - 1, 3\), 3\) \+ 1\)\) - 2, 1\), (\w+)\) - 1, 2\) \+ 1\)\) - 1\) \* \2 \+ \(div\(min\(max\(\(px\3 \+ \(mod\(__ct_kf - 1, 3\) \+ 1\)\) - 2, 1\), \4\) - 1, 2\) \+ 1\)\]", t)
    a1, side1, lay, out = s1.group(1), s1.group(2), s1.group(3), s1.group(4)
    s2 = re.search(r"= (\w+)\[\(\(\(\(div\(__ct_kf - 1, 9\) \+ 1\) - 1\) \* (\w+) \+ min\(max\(\(py%s \+ \(mod\(div\(__ct_kf - 1, 3\), 3\) \+ 1\)\) - 2, 1\), (\w+)\)\) - 1\) \* \2 \+ min\(max\(\(px%s \+ \(mod\(__ct_kf - 1, 3\) \+ 1\)\) - 2, 1\), \3\)\]" % (lay, lay), t)
    a2, side2 = s2.group(1), s2.group(2)
    assert side2 == out, (side2, out)
    # replace the B gathers
    pat1 = re.compile(r"= %s\[\(\(\(\(div\(__ct_kf - 1, 9\) \+ 1\) - 1\) \* %s \+ \(div\(min\(max\(\(py%s \+ \(mod\(div\(__ct_kf - 1, 3\), 3\) \+ 1\)\) - 2, 1\), %s\) - 1, 2\) \+ 1\)\) - 1\) \* %s \+ \(div\(min\(max\(\(px%s \+ \(mod\(__ct_kf - 1, 3\) \+ 1\)\) - 2, 1\), %s\) - 1, 2\) \+ 1\)\]" % (a1, side1, lay, out, side1, lay, out))
    pat2 = re.compile(r"= %s\[\(\(\(\(div\(__ct_kf - 1, 9\) \+ 1\) - 1\) \* %s \+ min\(max\(\(py%s \+ \(mod\(div\(__ct_kf - 1, 3\), 3\) \+ 1\)\) - 2, 1\), %s\)\) - 1\) \* %s \+ min\(max\(\(px%s \+ \(mod\(__ct_kf - 1, 3\) \+ 1\)\) - 2, 1\), %s\)\]" % (a2, side2, lay, out, side2, lay, out))
    t, n1 = pat1.subn(lambda m: "= %s[div(__ct_kf - 1, 9) * (%s * %s) + unsafe_trunc(Int64, __ct_sh[%d + (mod(__ct_kf - 1, 9) * %d + __ct_cc) + 1])]" % (a1, side1, side1, nf, W), t)
    t, n2 = pat2.subn(lambda m: "= %s[div(__ct_kf - 1, 9) * (%s * %s) + unsafe_trunc(Int64, __ct_sh[%d + (mod(__ct_kf - 1, 9) * %d + __ct_cc) + 1])]" % (a2, side2, side2, nf + 9 * W, W), t)
    # replace the weight gathers (both branches)
    patw = re.compile(r"= wts\[(\w+) \+ \(\(\((\w+) - 1\) \* (\([^)]*\)) \+ (?:0|\w+) \+ \(div\(__ct_kf - 1, 9\) \+ 1\)\) - 1\) \* 9 \+ \(\(mod\(div\(__ct_kf - 1, 3\), 3\) \+ 1\) - 1\) \* 3 \+ \(mod\(__ct_kf - 1, 3\) \+ 1\)\]")
    t, nw = patw.subn(lambda m: "= wts[%s + (%s - 1) * %s * 9 + (__ct_kn + __ct_kk) + 1]" % (m.group(1), m.group(2), m.group(3)), t)
    assert "__ct_lo = 1" in t
    # the table build and a barrier, after the thread's linear index
    build = f"""            for __ct_q = __ct_tl:256:{9 * W - 1}
                __ct_r = div(__ct_q, {W})
                __ct_c2 = __ct_q - __ct_r * {W}
                __ct_pp = __ct_c0 + __ct_c2
                if __ct_pp < __ct_N
                    __ct_py = mod(div(__ct_pp, {out}), {out}) + 1
                    __ct_px = mod(__ct_pp, {out}) + 1
                    __ct_ky = div(__ct_r, 3)
                    __ct_kx = __ct_r - 3 * __ct_ky
                    __ct_yy = min(max((__ct_py + __ct_ky) - 1, 1), {out})
                    __ct_xx = min(max((__ct_px + __ct_kx) - 1, 1), {out})
                    __ct_sh[{nf} + __ct_q + 1] = Float64(div(__ct_yy - 1, 2) * {side1} + div(__ct_xx - 1, 2) + 1)
                    __ct_sh[{nf + 9 * W} + __ct_q + 1] = Float64((__ct_yy - 1) * {out} + __ct_xx)
                end
            end
            sync_threads()"""
    t, nb = re.subn(r"(            __ct_tl = __ct_ty \* 16 \+ __ct_tx\n)", lambda m: m.group(1) + build + "\n", t, count=1)
    t = t.replace("CuDynamicSharedArray(Float64, %d)" % nf, "CuDynamicSharedArray(Float64, %d)" % (nf + 18 * W), 1)
    assert n1 > 0 and n2 > 0 and nw > 0 and nb == 1, (n1, n2, nw, nb)
    return t, dict(W=W, nf=nf, extra_shmem_bytes=8 * 18 * W, n_b1=n1, n_b2=n2, n_w=nw)

def main(src, dst):
    s = open(src).read().split("\n")
    out = []; info = {}
    i = 0
    while i < len(s):
        m = re.match(r"function (cuda_kernel_unet2_b_(9|11)_(n16|n32|m16|m32|g32|)_?t)!\(", s[i])
        if m:
            j = i
            while s[j] != "end": j += 1
            old = m.group(1); tile = m.group(3) or "t"
            new = "cuda_kernel_unet2_b_%s_%s_v1" % (m.group(2), tile)
            body, inf = transform(s[i:j + 1], old + "!", new + "!")
            out.append(body); info[new] = inf
            i = j + 1
        else:
            i += 1
    open(dst, "w").write("\n".join(out) + "\n")
    import json; print(json.dumps(info, indent=0)[:1500])

main(sys.argv[1], sys.argv[2])
