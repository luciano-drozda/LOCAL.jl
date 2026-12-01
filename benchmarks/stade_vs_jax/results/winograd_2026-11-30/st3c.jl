# st3c(uu, vv, mm, tt, cin, cout, nb)
#
# Stage 3 of the Winograd convolution alone, batch outermost: nb independent products mm_p(cout x tt) = uu_p(cout x cin) * vv_p(cin x tt).
#
# uu: filters, nb matrices of cout x cin (row major), length nb * cout * cin
# vv: input blocks, nb matrices of cin x tt (row major), length nb * cin * tt
# mm: products, nb matrices of cout x tt (row major), filled in place
# tt: tiles (columns of a product)
# cin: input channels (inner length)
# cout: output channels (rows of a product)
# nb: number of products (batch)
function st3c(uu, vv, mm, tt, cin, cout, nb)
    for im = 1:nb * cout * tt
        tl3 = mod(im - 1, tt) + 1
        oc3 = mod(div(im - 1, tt), cout) + 1
        p3 = div(im - 1, tt * cout) + 1
        acc = 0.0
        for ci3 = 1:cin
            acc += uu[(p3 - 1) * cout * cin + (oc3 - 1) * cin + ci3] * vv[(p3 - 1) * cin * tt + (ci3 - 1) * tt + tl3]
        end
        mm[im] = acc
    end
    return nothing
end
