using Gridap
using DataFrames
using CSV
include("/code/multiprimal_unfitted.jl")



function spatialtestcase()
    "only to set all parameters"
    Cm = 1
    Δt = 0.5
    σ_i = 1
    σ_e = 2
    S(x) = sin(π*x[1])*cos(π*x[2])
    S_grad1(x)= π*cos(π*x[1])*cos(π*x[2])
    S_grad2(x)= -π*sin(π*x[1])*sin(π*x[2])
    grad1(x) = 2*x[1]#+2*(x[1]+1)*x[2]*cos((x[1]+1)^2)
    grad2(x) = 2*x[2]#+sin((x[1]+1)^2)
    length(x)= sqrt(grad1(x)^2+grad2(x)^2)
    Im(x) =(S_grad1(x)*grad1(x) +S_grad2(x)*grad2(x))*1/length(x)  #(x[1]+x[2])*
    u_i(x)= 1/σ_i*S(x)
    u_e(x) =   1/σ_e*S(x)#0.5
    g_i(x) =  2*π^2*sin(π*x[1])*cos(π*x[2])
    g_e(x) = g_i(x)
    f(x) =(Cm)^(-1)*Δt*Im(x) +( 1/σ_i- 1/σ_e)*S(x)
    params=[σ_e,σ_i,Cm,Δt] 
    v(x)= ( 1/σ_i- 1/σ_e)*S(x)
    (u_e,u_i,g_e,g_i,f,params,Im,v)
end



function sensitivity_multi(n,M,γg,savepath)
    "Performs a sensitivity analysis"
    u_e,u_i,g_e,g_i,f,params,Im,v=spatialtestcase()
    functions = [u_e,f,g_e,g_i]
    conds = Float64[]
    deltas = Float64[]
    r=0.5
    for  m =1:(M-1)
        delta=m/M
        ϕ = AnalyticalGeometry(x->(x[1]-delta/n)^2+(x[2]^2-delta/n)-r^2)
        uhe,uhi,Ih,Ωe,Ωi,Γ,h, condn = solve_pde_unfitted_multi(n,functions,params,ϕ,γg,true, (-1,1,-1,1))
        push!(conds,condn)
        push!(deltas,delta)
    end
    df= DataFrame([deltas,conds],["delta","cond"])
    CSV.write(savepath*"sensitivitymulti"*string(γg)*"csv", df)
    nothing
end

function main()
    M = 500 #number of steps (paper: 500; code: 4)
    # xmas: the ghost-penalty weight of the paper's Fig. 6d, 0.1 (the published
    # loop runs 0 and 1; configs/sensitivity_pde_M50_gx.jl found 0.1 matches
    # the figure); the unstabilised curve is the M = 500 run of
    # sensitivity_pde_M500.jl (gamma = 0), not repeated here
    n = 32
    for γ in [0.1]
        sensitivity_multi(n,M,γ,"results/")
    end
end

main()