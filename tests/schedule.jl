include("live_snow.jl")
function compare(folder)
    path=joinpath(folder,"schedule")
    data=rows(path*".csv")
    stats=[parse.(Int,split(line,',')) for line in readlines(path*".stats")]
    @assert length(data)==length(stats)==8
    println("shape,variant,steps,solve_s,total_s,heel_mm,mg,batches,active_sum,inserted,removed,final_rmse_mm,all_rmse_mm,max_mm,final_peak_mm,above_0p1")
    for shape in 1:2, v in 2:5
        r=only(x for x in data if x.shape==shape && x.variant==v)
        _,_,batches,total,added,removed=only(x for x in stats if x[1]==shape && x[2]==v)
        @assert r.mg>=r.landed_mg>0 && r.mass_error_mg<.001*r.mg
        @assert r.momentum_error_Ns<.001*r.exchange_Ns && 0<r.solve_s<=r.total_s
        @assert isodd(v) ? 0<batches<r.steps : batches==0
        @assert v>=4 ? total>added>removed>=0 : total==added==removed==0
        function surface(j)
            f=joinpath(folder,"sched$shape$j.height")
            @assert filesize(f)==4*2000*82
            h=read!(f,zeros(Float32,2000,82))
            @assert all(isfinite,h)
            h
        end
        e=(surface(v)-surface(2)).*1000
        f=joinpath(folder,"sched$shape$v.flakes")
        n,rest=divrem(filesize(f),160)
        @assert rest==0 && n>0
        points=read!(f,zeros(Float32,5,8,n))
        @assert all(isfinite,points) && minimum(points[5,:,:])>0
        println(join((shape,v,Int(r.steps),r.solve_s,r.total_s,r.heel_mm,r.mg,batches,total,added,removed,
            sqrt(mean(abs2,e[:,end])),sqrt(mean(abs2,e)),maximum(abs,e),maximum(abs,e[:,end]),count(d->abs(d)>.1,e)),","))
    end
end
function kick(path)
    data=rows(path)
    @assert length(data)==32
    time=[only(r.ms for r in data if r.trial==i && r.variant==v) for i=0:7,v=2:5]
    @assert all(>(0),time)
    println((;reuse_given_batch=median(time[:,4]./time[:,2]),wins=count(time[:,4].<time[:,2])))
    for v in 2:5
        s=filter(r->r.variant==v,data)
        println((;v,ms=median(time[:,v-1]),ratio=median(time[:,v-1]./time[:,1]),
                 wins=count(time[:,v-1].<time[:,1]),steps=extrema(r.steps for r in s),
                 rms_max=maximum(r.rms_mm for r in s),peak=maximum(r.max_mm for r in s)))
    end
end
compare(ARGS[1])
length(ARGS)>1 && kick(ARGS[2])
