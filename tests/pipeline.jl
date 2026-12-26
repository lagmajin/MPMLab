include("live_snow.jl")

function compare_pipeline(folder)
    data=rows(joinpath(folder,"pipeline.csv"))
    stats=[parse.(Int,split(line,',')) for line in readlines(joinpath(folder,"pipeline.stats"))]
    @assert length(data)==length(stats)==12
    for shape in 1:2
        getrow(v)=only(r for r in data if r.shape==shape && r.variant==v)
        function surface(v)
            path=joinpath(folder,"pipe$shape$v.height")
            @assert filesize(path)==4*2000*82
            h=read!(path,zeros(Float32,2000,82))
            @assert all(isfinite,h)
            h
        end
        for (v,ref) in ((5,5),(6,5),(7,5),(10,5),(8,5),(8,10),(9,5),(9,8))
            r=getrow(v)
            _,_,batches,total,added,removed=only(x for x in stats if x[1]==shape && x[2]==v)
            @assert 0<batches<r.steps && total>added>removed>=0
            @assert r.mg>=r.landed_mg>0 && r.mass_error_mg<.001*r.mg
            @assert r.momentum_error_Ns<.001*r.exchange_Ns && 0<r.solve_s<=r.total_s
            f=joinpath(folder,"pipe$shape$v.flakes")
            n,rest=divrem(filesize(f),160)
            @assert rest==0 && n>0
            points=read!(f,zeros(Float32,5,8,n))
            @assert all(isfinite,points) && minimum(points[5,:,:])>0
            @assert all(points[5,j,:]==points[5,1,:] for j in 2:8)
            e=1000 .* (surface(v)-surface(ref))
            vals=(r.total_s,r.heel_mm,r.mg,r.landed_mg,sqrt(mean(abs2,e[:,end])),sqrt(mean(abs2,e)),
                  maximum(abs,e),count(d->abs(d)>.1,e),n)
            println(join((shape,v,ref,round.(vals,digits=6)...),","))
        end
    end
end

function short_pipeline(file)
    data=rows(file)
    @assert length(data)==32
    t=[only(r.ms for r in data if r.trial==i && r.variant==v) for i=0:7,v=5:8]
    for j=1:4
        println("short ",j+4," ",median(t[:,j])," ms, ratio ",median(t[:,j]./t[:,1])," wins ",sum(t[:,j].<t[:,1]))
    end
end
println("shape,variant,ref,total_s,heel_mm,mg,landed_mg,final_rmse_mm,all_rmse_mm,max_mm,above_0p1,groups")
foreach(compare_pipeline,ARGS)
short_pipeline(joinpath(first(ARGS),"graphkick.csv"))
