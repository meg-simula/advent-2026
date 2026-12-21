# xmas copy of EMI_hh_simulate.jl (Zenodo 8068506): settings and outputs only,
# marked 'xmas:'; the simulation is unchanged.
using Gridap
using DataFrames 
using CSV
using GridapEmbedded
using GridapEmbedded.Interfaces
using STLCutters
using Gridap.Algebra


""" Runs the the simulation of the coupled EMI and Hogdkin Huxley model"""

function spatial_stimulus(x) #applying stimulus to the spatial domain defined. 
    if x[2]>100
       return 1
    else 
        return 0
    end
end

function hogdkin_huxley(v_0,m_0,h_0,n_0,t,τ,dΓ,Cm) #create the RHS in hogdkin huxley 
    E_na =50
    E_k = -77
    E_leak = -54.4
    g_na = 1.2e-3            
    g_k = 3.6e-4             
    g_leak = 4e-6
    v_rest=-65  
    g_stim=7e-3

    I_na= g_na*m_0*m_0*m_0*h_0*(v_0-E_na)
    I_k = g_k*n_0*n_0*n_0*n_0*(v_0-E_k)
    I_leak = g_leak*(v_0-E_leak)

    v_M = v_0 -v_rest 
    alpha_m = 0.1*(25 - v_M)/(exp∘((25 - v_M)/10) - 1)
    beta_m = 4*(exp∘(-v_M/18))
    alpha_h = 0.07*(exp∘(-v_M/20))
    beta_h = 1/(exp∘((30-v_M)/10) + 1)
    alpha_n = 0.01*(10-v_M)/(exp∘((10-v_M)/10) - 1)
    beta_n = 0.125*(exp∘(-v_M/80))

    on_off=0
    if t<0.5 
        on_off=1
    end 
    l_ode((w1,w2,w3,w4)) =rhs1(w1)+  rhs2(w2) +rhs3(w3) + rhs4(w4) + τ/Cm*rhs5(w1) 
    rhs1(w1)=(∫((v_0-τ/Cm*I_na-τ/Cm*I_k-τ/Cm*I_leak)*w1)dΓ) 
    rhs2(w2) = ∫((m_0+τ*alpha_m*(1-m_0)-τ*beta_m*m_0)*w2)dΓ
    rhs3(w3) = ∫((h_0+τ*alpha_h*(1-h_0)-τ*beta_h*h_0)*w3)dΓ
    rhs4(w4) = ∫((n_0+τ*alpha_n*(1-n_0)-τ*beta_n*n_0)*w4)dΓ
    rhs5(w1)=∫(on_off*g_stim*w1*spatial_stimulus)dΓ
  return l_ode
end

function emi_hogdkin_huxley(filename,M,dt,functions,params,n_x,n_y,n_z,path,save=true)
    degree = 3
    γg = 0.1
    γg2 = 0.1

    v0,m0,h0,n0 = functions 
    σ_e,σ_i,Cm= params
    ue_bc(x)=0

    geo1=  STLGeometry( filename)
    pmin,pmax = get_bounding_box(geo1) 
    pmin = pmin - 8
    pmax = pmax + 8
    diagonal = pmax-pmin
    y_lenght=diagonal[2]
    h = y_lenght/n_y
    partition = (n_x,n_y,n_z)
    bgmodel = CartesianDiscreteModel(pmin,pmax,partition) 
    cutgeo,facet_to_inoutcut = cut(bgmodel,geo1)
    
    Ωe = Triangulation(cutgeo,PHYSICAL_OUT)
    Ωe_act = Triangulation(cutgeo,ACTIVE_OUT)
    Ωi =  Triangulation(cutgeo,PHYSICAL_IN)
    Ωi_act = Triangulation(cutgeo,ACTIVE_IN)
    Γ = EmbeddedBoundary(cutgeo)
    Γgi = GhostSkeleton(cutgeo,CUT_IN)
    Γge = GhostSkeleton(cutgeo,CUT_OUT)
    n_Γge = get_normal_vector(Γge)
    n_Γgi = get_normal_vector(Γgi)
    dΩi = Measure(Ωi,degree)
    dΩe = Measure(Ωe,degree)
    dΓ = Measure(Γ,degree)
    dΓge = Measure(Γge,degree)
    dΓgi = Measure(Γgi,degree)
    Ωc = Triangulation(cutgeo,CUT)
    Γgc = GhostSkeleton(cutgeo,CUT)
    dΓgc = Measure(Γgc,degree)
    n_Γgc = get_normal_vector(Γgc)

    Ve = TestFESpace(Ωe_act,ReferenceFE(lagrangian,Float64,1),conformity=:H1,dirichlet_tags="boundary")
    Vi = TestFESpace(Ωi_act,ReferenceFE(lagrangian,Float64,1),conformity=:H1)
    Ue = TrialFESpace(Ve,ue_bc)
    Ui = TrialFESpace(Vi)
    Vc = TestFESpace(Ωc,ReferenceFE(lagrangian,Float64,0),conformity=:L2)
    Uc = TrialFESpace(Vc)
    VO = TestFESpace(Ωc,ReferenceFE(lagrangian,Float64,1),conformity=:H1)
    UO = TrialFESpace(VO,ue_bc) 

    U_PDE=MultiFieldFESpace([Ue,Ui,Uc])
    V_PDE=MultiFieldFESpace([Ve,Vi,Vc])
    V_ODE = MultiFieldFESpace([VO,VO,VO,VO])
    U_ODE = MultiFieldFESpace([UO,UO,UO,UO])

    ϵ=Cm^(-1)*dt
    scale_s = (ϵ+h)
    s_h(im,jm)=∫(γg*(ε+h)*jump(im)*jump(jm))dΓgc 
    g_h((ue,ui),(ve,vi))=(
        ∫((γg*h^3)*jump(n_Γge⋅∇(ve))*jump(n_Γge⋅∇(ue)))dΓge 
            +∫((γg*h^3)*jump(n_Γgi⋅∇(vi))*jump(n_Γgi⋅∇(ui)))dΓgi)

    a((ue,ui,im),(ve,vi,jm))=(σ_e*∫(∇(ue)⋅∇(ve))dΩe - ∫((ve*im))dΓ + σ_i*∫(∇(ui)⋅∇(vi))dΩi  + ∫(vi*im)dΓ
        - ∫(ue*jm)dΓ    +  ∫(ui*jm)dΓ -  ∫((ϵ*jm*im))dΓ  + g_h((ue,ui),(ve,vi)) - ∫(scale_s*jump(im)*jump(jm))dΓgc  )

    
    s_h1(u1,v1)=∫( (γg2*h^2)*jump(n_Γgc⋅∇(v1))*jump(n_Γgc⋅∇(u1)))dΓgc  
    stab_ode(u,v)=∫(u*v)dΓ + s_h1(u,v)
    lhs_ode((v,m,h,n),(w1,w2,w3,w4)) = stab_ode(v,w1)+stab_ode(m,w2)+stab_ode(h,w3)+stab_ode(n,w4)

    v_0=interpolate(v0,VO)
    m_0 = interpolate(m0,VO)
    h_0 = interpolate(h0,VO)
    n_0 = interpolate(n0,VO)
    
    uhes,uhis,Ims,v_s=Float64[],Float64[],Float64[],Float64[] #for saving value in one point
    ms,hs,ns=Float64[],Float64[],Float64[]  # xmas: the gating variables at the same probe point

    init_rhs_ode=hogdkin_huxley(v_0,m_0,h_0,n_0,dt,dt,dΓ,Cm)
    A_ode = assemble_matrix(lhs_ode,U_ODE,V_ODE)
    b_ode = assemble_vector(init_rhs_ode,V_ODE)
    op_ode = AffineOperator(A_ode, b_ode)
    lu = LUSolver()
    dof_vals_ode  = fill(4.0, num_free_dofs(V_ODE))
    cache = solve!(dof_vals_ode,lu,op_ode)
    v_0,m_0,h_0,n_0= FEFunction(U_ODE,dof_vals_ode)

    l_init_pde((ve,vi,jm)) = ∫(v_0*jm)dΓ  
    A_pde = assemble_matrix(a,U_PDE,V_PDE)
    b_pde = assemble_vector(l_init_pde,V_PDE)
    op_pde = AffineOperator(A_pde, b_pde)
    dof_vals_pde  = fill(4.0, num_free_dofs(V_PDE))
    cache_pde = solve!(dof_vals_pde,lu,op_pde)
    uhe,uhi,Im= FEFunction(V_PDE, dof_vals_pde) 
    v_0  = uhi - uhe
    push!(uhis,(evaluate(uhi, Point(-9.7,72,2.6))))
    push!(uhes,(evaluate(uhe,  Point(-10.4,72,2.6)))) 
    push!(v_s,(evaluate(v_0, Point(-10.118,72,2.583)))) 
    push!(Ims,(evaluate(Im, Point(-10.118,72,2.583)))) 
    push!(ms,evaluate(m_0,Point(-10.118,72,2.583))); push!(hs,evaluate(h_0,Point(-10.118,72,2.583))); push!(ns,evaluate(n_0,Point(-10.118,72,2.583)))  # xmas
    if save == true 
        # xmas: the cut background cells and the active intracellular mesh, once
        writevtk(Ωc,path*"cutcells")
        writevtk(Ωi_act,path*"active_in")
        writevtk(Γ,path*"transmembrane1"*".vtu",cellfields=["v_0"=>v_0])
        writevtk(Ωi,path*"intracellular1"*".vtu",cellfields=["ui"=>uhi])
        writevtk(Ωe,path*"extracellular1"*".vtu",cellfields=["ue"=>uhe])
        writevtk(Γ,path*"current1"*".vtu",cellfields=["Im"=>Im])
    end
    for tt=2:M
        t_it= dt*tt
        rhs = hogdkin_huxley(v_0,m_0,h_0,n_0,t_it,dt,dΓ,Cm)
        b_ode = assemble_vector(rhs,V_ODE)
        op_ode = AffineOperator(A_ode, b_ode)
        cache = solve!(dof_vals_ode,lu,op_ode,cache,false)
        v_0,m_0,h_0,n_0= FEFunction(V_ODE,dof_vals_ode)

        l((ve,vi,jm)) = ∫(v_0*jm)dΓ 
        b_pde = assemble_vector(l,V_PDE)
        op_pde = AffineOperator(A_pde,b_pde)
        cache_pde = solve!(dof_vals_pde,lu,op_pde,cache_pde,false)
        uhe,uhi,Im= FEFunction(V_PDE, dof_vals_pde)

        v_0  = uhi - uhe
        push!(uhis,(evaluate(uhi, Point(-9.70938,72,2.65518))))
        push!(uhes,(evaluate(uhe,  Point(-10.4,72,2.6))))
        push!(v_s,(evaluate(v_0, Point(-10.118,72,2.583)))) 
        push!(Ims,(evaluate(Im, Point(-10.118,72,2.583)))) 
        push!(ms,evaluate(m_0,Point(-10.118,72,2.583))); push!(hs,evaluate(h_0,Point(-10.118,72,2.583))); push!(ns,evaluate(n_0,Point(-10.118,72,2.583)))  # xmas
        # xmas: the membrane potential every step, the volumes every VOL steps
        if save == true && tt%SURF == 0
            writevtk(Γ,path*"transmembrane$tt"*".vtu",cellfields=["v_0"=>v_0])
        end
        if save == true && tt%VOL == 0
            writevtk(Ωi,path*"intracellular$tt"*".vtu",cellfields=["ui"=>uhi])
            writevtk(Ωe,path*"extracellular$tt"*".vtu",cellfields=["ue"=>uhe])
            writevtk(Γ,path*"current$tt"*".vtu",cellfields=["Im"=>Im])
        end
    end
    (uhes,uhis,v_s,Ims,h,ms,hs,ns)  # xmas: + gating variables
end

function main(nx::Int,ny::Int,nz::Int,T::Float64,M::Int,path::String="../plots",save::Bool=true)
    """
    nx, ny, nz: number of elements in x,y and z direction. 
    T: Endtime 
    M: number of timesteps 
    path: path to solve plots and table with results 
    save: True if vtkfiles are to be stored  
    """
    params=[0.7,0.3,2e-5]  #[sigma_e, sigma_i, C_m]
    v0(x) =  -67
    m0(x) =  0.0379
    h0(x) =  0.688
    n0(x) =  0.276
    functions=[v0,m0,h0,n0]
    mkpath(path)
    stl_file="/work/results/neuron/14dpi_WT7_S5_2.CNG_post_processed.stl"  # xmas: unpacked here
    dt = T/M 
    t_1 = time()
    uhes,uhis,v_s,Im,h,ms,hs,ns=emi_hogdkin_huxley(stl_file,M,dt,functions,params,nx,ny,nz,path,save)
    ts1=LinRange(dt,T,M)
    ts=collect(ts1)
    df=DataFrame([ts,v_s,uhis,uhes,Im,ms,hs,ns],["t","membrane","intra","extra","current","m","h","n"])  # xmas: + m, h, n
    CSV.write(path*"dataframe.csv",df)
    println("Total time used:")
    println(time()-t_1)
end


# xmas: the published time step (0.01 ms), end time from EMI_T (the paper's
# Fig. 7: 0-1.5 ms); outputs under results/neuron/
const SURF = parse(Int, get(ENV, "EMI_SURF", "1"))
const VOL = parse(Int, get(ENV, "EMI_VOL", "5"))
T_end = parse(Float64, get(ENV, "EMI_T", "1.5"))
# EMI_RES: one of the paper's refinements (Fig. 7h-j: 54,73,18 / 78,106,26 /
# 108,146,36); the published call used 78,106,36
nx, ny, nz = parse.(Int, split(get(ENV, "EMI_RES", "78,106,36"), ","))
main(nx,ny,nz,T_end,round(Int, T_end/0.01),"/work/results/neuron/run/",true)
#for convergence study comment out below  
#main(54,73,18,1.5,150,"../plots2/",false)
#main(78,106,26,1.5,150,"../plots3/",false)