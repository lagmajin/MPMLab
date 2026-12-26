# SI length in the MPM interface, millimetres for the footprint template.
# x runs from heel to toes. The arch is higher on the medial (+z) side.
const lobes=[
 (-88.,  0., 39.,32., 0.,32.),
 (-53., -7., 47.,30., 5.,30.),
 (-12.,-16., 52.,24., 4.,29.),
 ( 32.,-10., 45.,39., 2.,32.),
 ( 49., 12., 30.,39., 0.,30.),
 ( 54.,-23., 26.,25., 1.,27.),
 (100., 37., 23.,14., 2.,16.),
 (103., 10., 19.,10., 4.,13.),
 ( 98.,-11., 17., 9., 5.,12.),
 ( 91.,-29., 15., 8., 6.,11.),
 ( 81.,-44., 12., 7., 7.,10.)]
function makefoot(path,shape=lobes)
    open(path,"w") do io
        for z=-66:2:66,y=-12:2:60,x=-144:2:144
            phi=20.
            for (a,b,l,w,base,r) in shape
                v=.66r
                d=sqrt(((x-a)/l)^2+((z-b)/w)^2+((y-base-v)/v)^2)
                phi=min(phi,(d-1)*min(v,w,l))
            end
            write(io,Float32(.001phi))
        end
    end
end
# Shorter, wider, mirrored forefoot with longer second toe, lower arch.
other=[(.85x+(i==8 ? 9 : 0),-1.08z,.87l,1.12w,i in (2,3) ? 1. : y,r)
       for (i,(x,z,l,w,y,r)) in enumerate(lobes)]
mkpath("build")
makefoot("build/other.bin",other)
makefoot("build/held.bin",lobes)
