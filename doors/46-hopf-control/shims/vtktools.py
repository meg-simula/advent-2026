"""Minimal stand-in for Fluidity's vtktools.vtu, as the Rayleigh-Benard
example uses it (Rayleigh_Benard/L2tracking_PDEconstraint.py: the initial
guess read from Initial_guess/solution.vtu): read a .vtu and probe its point
data at given points with VTK's probe filter. The paper's environment had it
from Fluidity; the 2023-08 Firedrake image has VTK but not vtktools."""

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy


class vtu:
    def __init__(self, filename):
        r = vtk.vtkXMLUnstructuredGridReader()
        r.SetFileName(filename)
        r.Update()
        self.ugrid = r.GetOutput()

    def ProbeData(self, coordinates, name):
        pts = vtk.vtkPoints()
        pts.SetData(
            numpy_to_vtk(np.ascontiguousarray(coordinates, dtype=float), deep=True)
        )
        poly = vtk.vtkPolyData()
        poly.SetPoints(pts)
        probe = vtk.vtkProbeFilter()
        probe.SetInputData(poly)
        probe.SetSourceData(self.ugrid)
        probe.Update()
        out = vtk_to_numpy(probe.GetOutput().GetPointData().GetArray(name))
        return out.reshape(len(coordinates), -1)
