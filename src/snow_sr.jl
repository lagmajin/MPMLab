# Paired surface residuals. Work entirely in mm, relative to the flank strips.
using LinearAlgebra, Random, Statistics
BLAS.set_num_threads(1)

function fields(name, dx)
    a = Array{Float32}(undef,400÷dx,320÷dx,2,40)
    open("build/$name$dx.bin") do io
        read!(io,a)
        @assert eof(io) && all(isfinite,a)
    end
    a
end

function relief(a)
    h = a[:,:,1,:]
    n = size(h,2)÷10  # same 32 mm strips at both resolutions
    for t in axes(h,3)
        @views h[:,:,t] .= (mean(h[:,1:n,t])+mean(h[:,end-n+1:end,t]))/2 .- h[:,:,t]
    end
    h
end

function inputs(a,plastic=true)
    h = relief(a)
    x = zeros(Float32,18,500*40)
    b = zeros(Float32,4,500*40)
    for t=1:40, j=1:20, i=1:25
        k = i+25*(j-1)+500*(t-1)
        for v=-1:1, u=-1:1
            l = 5+u+3v
            r,s = clamp(i+u,1,25),clamp(j+v,1,20)
            x[l,k] = h[r,s,t]/10
            plastic && (x[l+9,k] = a[r,s,2,t]*5)
        end
        for v in (-1,1), u in (-1,1)
            b[1+(u+1)÷2+(v+1),k] = (9x[5,k]+3x[5+u,k]+3x[5+3v,k]+x[5+u+3v,k])*.625f0
        end
    end
    x,b
end

pack(h) = reshape(permutedims(reshape(h,2,25,2,20,40),(1,3,2,4,5)),4,:)
unpack(y) = reshape(permutedims(reshape(y,2,2,25,20,40),(1,3,2,4,5)),50,40,40)

function train(plastic=true)
    examples = map(("fresh","packed")) do name
        x,b = inputs(fields(name,16),plastic)
        x,pack(relief(fields(name,8)))-b
    end
    x,y = (hcat(getindex.(examples,i)...) for i=1:2)
    rng = Xoshiro(353)
    w = (randn(rng,Float32,32,18)*.22f0, zeros(Float32,32,1),
         randn(rng,Float32,4,32)*.12f0, zeros(Float32,4,1))
    m,v = zero.(w),zero.(w)
    a,c,d,e = w
    for step=1:1200
        ix = rand(rng,axes(x,2),256)
        z = x[:,ix]
        h = tanh.(a*z .+ c)
        g = (d*h .+ e .- y[:,ix])/512
        q = (d'*g).*(1 .- h.^2)
        for (p,r,s,grad) in zip(w,m,v,(q*z',sum(q,dims=2),g*h',sum(g,dims=2)))
            @. r = .9f0*r + .1f0*grad
            @. s = .999f0*s + .001f0*grad^2
            scale = .006f0*sqrt(1-.999f0^step)/(1-.9f0^step)
            @. p -= scale*r/(sqrt(s)+1f-8)
        end
    end
    w
end

function predict(raw,w,plastic=true)
    x,b = inputs(raw,plastic)
    isnothing(w) && return unpack(b)
    a,c,d,e = w
    unpack(b .+ d*tanh.(a*x .+ c) .+ e)
end

function report()
    height_time = @elapsed simple=train(false)
    println("height_training_s=",height_time)
    open("build/height_mlp.f32","w") do io
        foreach(p->write(io,p),simple)
    end
    train_time = @elapsed w=train()
    open("build/snow_mlp.f32","w") do io
        foreach(p->write(io,p),w)
    end
    println("training_s=",train_time)
    coarse = fields("wet",16)
    target = relief(fields("wet",8))
    @assert unpack(pack(target)) == target
    heel = [hypot(8i-4-125.2,8j-4-160)<16 for i=1:50,j=1:40]
    depth(h) = mean(h[:,:,end][heel])
    println("reference_heel_mm=",depth(target))
    for (model,plastic) in ((nothing,false),(simple,false),(w,true))
        pred = predict(coarse,model,plastic)
        @assert all(isfinite,pred)
        ms = median([1000*(@elapsed predict(coarse,model,plastic)) for _=1:21])
        if !isnothing(model)
            write(plastic ? "build/wet_sr.f32" : "build/wet_height.f32",pred)
        end
        err = pred-target
        roi = err[11:40,12:29,11:end]
        println((;neural=!isnothing(model),plastic,ms,rmse=sqrt(mean(abs2,err)),
                 roi_rmse=sqrt(mean(abs2,roi)),heel_mm=depth(pred),max_mm=maximum(abs,err)))
    end
end
if isempty(ARGS)
    train() # warm compile
    report()
else
    length(ARGS) in (1,2) || error("expected material and optional height")
    name=ARGS[1]
    plastic = length(ARGS)==1
    plastic || ARGS[2]=="height" || error("expected height")
    w=(zeros(Float32,32,18),zeros(Float32,32,1),zeros(Float32,4,32),zeros(Float32,4,1))
    open(plastic ? "build/snow_mlp.f32" : "build/height_mlp.f32") do io
        foreach(p->read!(io,p),w)
        @assert eof(io)
    end
    suffix = plastic ? "replay" : "height_replay"
    write("build/$(name)_$suffix.f32",predict(fields(name,16),w,plastic))
end
