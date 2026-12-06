# Model B (one astrocyte in ECS), the paper's Fig. 2 run: dt = 0.1 ms,
# Nt = 2000 (200 ms), field output every 2 ms. The published model_B.py
# (Zenodo 10790439; the same on GitHub today) stops at its first source line;
# the changes it needs, all marked below:
#  1. `from dolfin import *` (Expression), as in the other models' scripts;
#  2. the sources' time is the problem's time constant (problem.t), as the
#     other models' stimuli;
#  3. the sources set in the ion dictionaries that the forms use
#     (problem.Na['f_e'], problem.K['f_e']); setting problem.Na_e_f does not
#     reach them;
#  4. the signs of the paper (Sec. 5.2): sodium removed, potassium added for
#     x < 0 and t <= 2 ms (the script has + for both), at half the stated
#     strength (0.5 instead of 1): with 1, a check run
#     raised [K]e by ~16 mM by 2 ms, the paper says "approximately 10 mM".
# The region x < 0.00033 m is the script's: the mesh is not centred at the
# origin (x from 300 to 375 um), and 330 um splits it as the paper's x < 0.
from EMIx import *
from dolfin import *  # (1)

if __name__ == "__main__":
    # global time step (s)
    dt = 0.0001
    time_steps = 2000  # the paper's Nt = 2000: 200 ms

    # single astocyte in ECS
    input_files = {
        "mesh_file": "../data/astro_in_ECS/offset_2/mesh0.xdmf",
        "facets_file": "../data/astro_in_ECS/offset_2/facets0.xdmf",
        "intra_restriction_dir": "../data/astro_in_ECS/offset_2/interior_restriction0.rtc.xdmf",
        "extra_restriction_dir": "../data/astro_in_ECS/offset_2/exterior_restriction0.rtc.xdmf",
    }

    tags = {"intra": 2, "extra": 1, "boundary": 4, "membrane": 3}

    # create EMI problem and ionic model
    problem = KNPEMI_problem(input_files, tags, dt)

    # set sources (2, 3, 4)
    t = problem.t
    problem.Na["f_e"] = Expression(
        "-0.5 * (x[0] < 0.00033) * (t <= 0.002)", t=t, degree=1
    )
    problem.K["f_e"] = Expression(
        " 0.5 * (x[0] < 0.00033) * (t <= 0.002)", t=t, degree=1
    )

    # add passive ionic model
    problem.add_ionic_model("Passive_K_pump")

    # solve with both .xdmf and .png output; fields every 20 steps (2 ms)
    solver = KNPEMI_solver(
        problem, time_steps, save_xdmf_files=True, save_png_files=True
    )
    solver.save_interval = 20
    solver.solve()
