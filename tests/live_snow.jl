using Statistics
function rows(path)
    lines=readlines(path)
    fields=Tuple(Symbol.(split(strip(first(lines),'\ufeff'),',')))
    records=[NamedTuple{fields}(parse.(Float64,split(line,','))) for line in lines[2:end]]
    @assert all(r->all(isfinite,values(r)),records)
    records
end

function verify(path)
    data=rows(path)
    @assert length(data)==6
    for shape=1:2, variant=0:2
        r=only(filter(v->v.shape==shape && v.variant==variant,data))
        @assert 0<r.solve_s<=r.total_s && 0<r.landed_mg<=r.mg+1e-6 && r.heel_mm>0
        if variant>0
            @assert r.exchange_Ns>0
            @assert r.momentum_error_Ns/r.exchange_Ns<1e-3
            @assert r.mass_error_mg/r.mg<1e-3
        end
        name="build/live$shape$variant.flakes"
        n,rest=divrem(filesize(name),5*8*4)
        @assert rest==0 && n>0
        a=read!(name,zeros(Float32,5,8,n))
        @assert all(isfinite,a) && minimum(a[5,:,:])>0
        for i in 2:8
            @assert a[5,i,:]==a[5,1,:] && a[1,i,:]==a[1,1,:]
        end
        # Opposite corners share the same centre.
        for i=2:4
            @assert a[2:4,i,:]+a[2:4,9-i,:] ≈ a[2:4,1,:]+a[2:4,8,:]
        end
        println((;shape,variant,n,sorts=ceil(Int,r.steps/(variant==2 ? 512 : 32)),r.total_s,r.heel_mm))
    end
end

function bench(path)
    data=rows(path)
    @assert length(data)==12
    a=[only(r.ms for r in data if r.pair==i && r.fast==j) for i=0:5,j=0:1]
    @assert all(>(0),a)
    println((;standard_ms=median(a[:,1]),fast_ms=median(a[:,2]),
        median_ratio=median(a[:,2]./a[:,1]),wins=count(a[:,2].<a[:,1]),
        worst_rms_mm=maximum(r.rms_mm for r in data),max_mm=maximum(r.max_mm for r in data)))
end
if abspath(PROGRAM_FILE)==@__FILE__
    verify(ARGS[1])
    length(ARGS)>1 && bench(ARGS[2])
end
