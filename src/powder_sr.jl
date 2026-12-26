using LinearAlgebra, Statistics, Random
BLAS.set_num_threads(1)
function packets(path)
    n,r=divrem(filesize(path),52)
    @assert r==0 && n>0
    p=read!(path,zeros(Float32,13,n))
    @assert all(isfinite,p)
    p
end
key(p,i)=(Int(p[1,i]),Int(p[2,i]))
function features(p)
    x=p[[8,9,10,11,12,5,6,7],:]
    x[4,:].*=20
    x[5,:].*=50
    x[6,:].=(x[6,:].-.2f0).*5
    x[7,:].=(x[7,:].-p[13,:]).*100
    x[8,:].=(x[8,:].-.16f0).*10
    x
end

# Conditional displacement and RMS spread in units of 5 mm.
function fit()
    lo=packets("build/train.low")
    hi=packets("build/train.high")
    idx=Dict(key(lo,i)=>i for i in axes(lo,2))
    y=zeros(Float32,6,size(lo,2))
    count=zeros(Int,size(lo,2))
    for j in axes(hi,2)
        i=get(idx,key(hi,j),0)
        i==0 && continue
        count[i]+=1
        for l=1:3
            d=(hi[l+4,j]-lo[l+4,i])*200
            y[l,i]+=d
            y[l+3,i]+=d*d
        end
    end
    keep=findall(>=(2),count)
    for i in keep,l=1:3
        y[l,i]/=count[i]
        y[l+3,i]=sqrt(max(0f0,y[l+3,i]/count[i]-y[l,i]^2))
    end
    x=features(lo)
    rng=Xoshiro(353)
    w=(randn(rng,Float32,24,8)*.25f0,zeros(Float32,24,1),randn(rng,Float32,6,24)*.1f0,zeros(Float32,6,1))
    m,v=zero.(w),zero.(w)
    a,b,c,d=w
    for t=1:900
        ids=rand(rng,keep,192)
        z=x[:,ids]
        h=tanh.(a*z .+ b)
        g=(c*h .+ d .- y[:,ids])/576
        q=(c'*g).*(1 .- h.^2)
        for (p,r,s,grad) in zip(w,m,v,(q*z',sum(q,dims=2),g*h',sum(g,dims=2)))
            @. r=.9f0*r+.1f0*grad
            @. s=.999f0*s+.001f0*grad^2
            step=.004f0*sqrt(1-.999f0^t)/(1-.9f0^t)
            @. p-=step*r/(sqrt(s)+1f-8)
        end
    end
    w
end

function restore(p,w)
    if isnothing(w)
        # Stokes response to a constant random wind over a short flight.
        tau=917f0*(200f-6)^2/(18*1.8f-5)
        y=zeros(Float32,6,size(p,2))
        for i in axes(p,2)
            age=p[11,i]
            y[4:6,i].=200*.28f0*(age+tau*expm1(-age/tau))
        end
    else
        a,b,c,d=w
        y=c*tanh.(a*features(p) .+ b) .+ d
    end
    out=Matrix{Float32}(undef,7,8size(p,2))
    for i in axes(p,2),j=0:7
        k=8i-7+j
        out[1,k]=p[1,i]
        out[2,k]=p[2,i]
        out[3,k]=(95+30j)*1f-6
        out[4,k]=p[4,i]/8
        # Eight corners match diagonal second moments. Suppress offsets at birth.
        len=0f0
        for l in 1:3
            sign=1-2*((j>>(l-1))&1)
            delta=.005f0*(y[l,i]+sign*max(0f0,y[l+3,i]))
            out[l+4,k]=delta
            len+=delta^2
        end
        limit=min(p[11,i]*1.5f0,.8f0*max(0f0,min(p[12,i],p[6,i]-p[13,i])))
        scale=min(1f0,limit/sqrt(len+1f-18))
        for l=5:7
            out[l,k]=p[l,i]+scale*out[l,k]
        end
    end
    out
end

# Relative L1 of airborne mass in 3D, including unmatched births and deaths.
function bins(p,dx)
    v=Dict{NTuple{4,Int},Float64}()
    for i in axes(p,2)
        k=(Int(p[1,i]),floor(Int,p[5,i]/dx),floor(Int,p[6,i]/dx),floor(Int,p[7,i]/dx))
        v[k]=get(v,k,0.)+p[4,i]
    end
    v
end
function score(p,hi,dx)
    t=bins(hi,dx)
    pred=bins(p,dx)
    sum(abs(get(pred,k,0.)-get(t,k,0.)) for k in union(keys(pred),keys(t)))/sum(values(t))
end
function run()
    fit()
    t=@elapsed w=fit()
    lo=packets("build/held.low")
    hi=packets("build/held.high")
    sr=restore(lo,w)
    analytic=restore(lo,nothing)
    simple_ms=median([1000*(@elapsed restore(lo,nothing)) for _=1:31])
    @assert all(isfinite,sr)
    @assert vec(sum(reshape(sr[4,:],8,:),dims=1)) ≈ lo[4,:]
    ms=median([1000*(@elapsed restore(lo,w)) for _=1:31])
    println((;train_s=t,ms,simple_ms,coarse=size(lo,2),restored=size(sr,2),reference=size(hi,2)))
    for dx in (.002,.004,.008)
        println((;dx,coarse=score(lo,hi,dx),analytic=score(analytic,hi,dx),neural=score(sr,hi,dx)))
    end
    write("build/held.sr",sr)
    open("build/powder_mlp.f32","w") do io
        foreach(p->write(io,p),w)
    end
end
run()
