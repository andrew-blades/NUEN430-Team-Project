import csv

import numpy as np
import scipy as sp
from scipy.optimize import minimize as sp_minimize
import os
import re
from pathlib import Path
import pandas as pd


# VOL = 0.0494801
# N_CELLS = np.array([
#    30_405_950,
#    13_645_372,
#    5_798_185,
#    2_488_794,    
# ])

# h = (VOL/N_CELLS)**(1/3)
# h = h/h[0] #Normalizing h
# Refinement_metric = h[1:]/h[:-1]

def calculate_h(volume:float, n_cells:np.ndarray):
    h = (volume/n_cells)**(1/3)
    h = h/h[0] #Normalizing h
    ref_metric = h[1:]/h[:-1]
    return h, ref_metric

def perform_Eca_decision_tree(phi, h_fit, identifier = 0):
    """
    Perform the Eca decision tree analysis.

    Parameters:
    phi : array-like
        The PHI values for the analysis.
    h_fit : array-like
        The normalized h values for the analysis.
    identifier : int, optional
        An identifier for the dataset, used for logging and error messages.
    
    Returns:


    """
    def Eca_LSE_unweighted(params, phi, h):
        phi_0, alpha, p = params
        S_RE_squared = np.sum((phi-(phi_0+alpha*h**p))**2) #Equation 8 Eca
        return (S_RE_squared)

    def stdv_Eca_LSE_unweighted(LSE_results:tuple, phi:np.ndarray, h:np.ndarray):
        phi_0, alpha, p = LSE_results
        variance = (np.sum((phi-(phi_0+alpha*h**p))**2)/(len(phi)-3))
        stdev = np.sqrt(variance)
        return stdev

    def Eca_LSE_weighted(params, phi, h):
        phi_0, alpha, p = params
        w = (1/h)/(np.sum(1/h)) #Equation 16 Eca
        S_RE_w_squared = np.sum(w*(phi-(phi_0+alpha*h**p))**2) #Equation 12 Eca
        return (S_RE_w_squared)

    def stdv_Eca_LSE_weighted(LSE_results:tuple, phi:np.ndarray, h:np.ndarray):
        phi_0, alpha, p = LSE_results
        w = (1/h)/(np.sum(1/h))
        n = len(phi)
        variance = (n*np.sum(w*(phi-(phi_0+alpha*h**p))**2)/(len(phi)-3)) #Can I pull n out of the sum? ****
        stdev = np.sqrt(variance)
        return stdev

    def solve_S1(phi, h, weighted:bool):
        """Solve the S1 system for phi_0 and alpha.

        Args:
            phi (np.ndarray): Observed values corresponding to the refinement sizes.
            h (np.ndarray): Refinement sizes corresponding to the observed values.
            weighted (bool): Whether to use normalized inverse-h weights.

        Returns:
            tuple: (phi_0, alpha, sigma), in that order. phi_0 is the fitted
                baseline, alpha is the S1 coefficient, and sigma is the
                residual standard deviation.
        """
        A = np.empty((2,2))
        b = np.empty(2)
        if weighted:
            w = (1/h)/(np.sum(1/h)) #Equation 16 Eca
        else:
            w = np.ones(len(h))

        A[0,0] = np.sum(w)
        A[0,1] = np.sum(w*h)
        A[1,0] = np.sum(w*h)
        A[1,1] = np.sum(w*h**2)

        b[0] = np.sum(w*phi)
        b[1] = np.sum(w*phi*h)

        result = np.linalg.solve(A, b)
        phi_0 = result[0]
        alpha = result[1]

        #Find stdev
        if weighted:
            sigma = np.sqrt(len(phi)*np.sum(w*((phi-(phi_0+alpha*h)))**2)/(len(phi)-2))
        else:
            sigma = np.sqrt(np.sum((phi-(phi_0+alpha*h))**2)/(len(phi)-2))
        
        return phi_0, alpha, sigma
    
    def solve_S2(phi, h, weighted:bool):
        """Solve the S2 system for phi_0 and alpha.

        Args:
            phi (np.ndarray): Observed values corresponding to the refinement sizes.
            h (np.ndarray): Refinement sizes corresponding to the observed values.
            weighted (bool): Whether to use normalized inverse-h weights.

        Returns:
            tuple: (phi_0, alpha, sigma), in that order. phi_0 is the fitted
                baseline, alpha is the S2 coefficient, and sigma is the
                residual standard deviation.
        """
        A = np.empty((2,2))
        b = np.empty(2)
        if weighted:
            w = (1/h)/(np.sum(1/h)) #Equation 16 Eca
        else:
            w = np.ones(len(h))
        A[0,0] = np.sum(w)
        A[0,1] = np.sum(w*h**2)
        A[1,0] = np.sum(w*h**2)
        A[1,1] = np.sum(w*h**4)

        b[0] = np.sum(w*phi)
        b[1] = np.sum(w*phi*h**2)

        result = np.linalg.solve(A, b)
        phi_0 = result[0]
        alpha = result[1]

        #Find stdev
        if weighted:
            sigma = np.sqrt(len(phi)*np.sum(w*((phi-(phi_0+alpha*h**2)))**2)/(len(phi)-2))
        else:
            sigma = np.sqrt(np.sum((phi-(phi_0+alpha*h**2))**2)/(len(phi)-2))
        
        return phi_0, alpha, sigma

    def solve_S12(phi, h, weighted:bool):
        """Solve the S12 system for phi_0, alpha_1, and alpha_2.

        Args:
            phi (np.ndarray): Observed values corresponding to the refinement sizes.
            h (np.ndarray): Refinement sizes corresponding to the observed values.
            weighted (bool): Whether to use normalized inverse-h weights.

        Returns:
            tuple: (phi_0, alpha_1, alpha_2, sigma), in that order. phi_0 is
                the fitted baseline, alpha_1 is the linear coefficient,
                alpha_2 is the quadratic coefficient, and sigma is the
                residual standard deviation.
        """
        A = np.empty((3,3))
        b = np.empty(3)

        if weighted:
            w = (1/h)/(np.sum(1/h)) #Equation 16 Eca
        else:
            w = np.ones(len(h))

        A[0,0] = np.sum(w)
        A[0,1] = np.sum(w*h)
        A[1,0] = np.sum(w*h)
        A[0,2] = np.sum(w*h**2)
        A[2,0] = np.sum(w*h**2)
        A[1,1] = np.sum(w*h**2)
        A[1,2] = np.sum(w*h**3)
        A[2,1] = np.sum(w*h**3)
        A[2,2] = np.sum(w*h**4)

        b[0] = np.sum(w*phi)
        b[1] = np.sum(w*phi*h)
        b[2] = np.sum(w*phi*h**2)

        result = np.linalg.solve(A, b)
        phi_0 = result[0]
        alpha_1 = result[1]
        alpha_2 = result[2]

        #Find stdev
        if weighted:
            sigma = np.sqrt(len(phi)*np.sum(w*((phi-(phi_0+alpha_1*h+alpha_2*h**2)))**2)/(len(phi)-3))
        else:
            sigma = np.sqrt(np.sum((phi-(phi_0+alpha_1*h+alpha_2*h**2))**2)/(len(phi)-3))

        return phi_0, alpha_1, alpha_2, sigma

    delta_RE_func = lambda alpha, h, power: alpha * h**power
    delta_1_func = lambda alpha, h: alpha * h
    delta_2_func = lambda alpha, h: alpha * h**2
    delta_12_func = lambda alpha_1, alpha_2, h: alpha_1 * h + alpha_2 * h**2
    Delta_phi_func = lambda phi: (np.max(phi)-np.min(phi))/(len(phi)-1)
    
    # Step 1, find p using the minimum p of weighted and unweighted minimized equations 8, 12
    phi_0_uw, alpha_uw, p_uw = sp_minimize(Eca_LSE_unweighted, [phi[0], (phi[-1] - phi[0]) / h_fit[-1]**2, 2.0], args=(phi, h_fit), method="Nelder-Mead").x
    phi_0_w, alpha_w, p_w = sp_minimize(Eca_LSE_weighted, [phi[0], (phi[-1] - phi[0]) / h_fit[-1]**2, 2.0], args=(phi, h_fit), method="Nelder-Mead").x

    anamolous = False
    #If both p are negative, order of convergence is considered anamolous. If one is negative, and the other isn't, discard the negative one.
    if p_w < 0 and p_uw <0:
        anamolous = True
        #raise Exception(f"Both p_w ({p_w}) and p_uw ({p_uw}) are negative. Data is considered anamolous. Identifier: {identifier}")
        print(f"Warning: Both p_w ({p_w}) and p_uw ({p_uw}) are negative. Data is considered anamolous. Identifier: {identifier}. Skipping to S evaluations")
    elif p_w < 0:
        print(f"p_w ({p_w}) is negative. Discarding. Identifier: {identifier}")
        p_w = float('inf')  # Set p_w to a large value to effectively ignore the weighted fit
        stdv_LSE_w = float('inf')
        delta_RE_w = float('inf')
        stdv_LSE_uw = stdv_Eca_LSE_unweighted((phi_0_uw, alpha_uw, p_uw), phi, h_fit)
        delta_RE_uw = delta_RE_func(alpha_uw, h_fit, p_uw)
    elif p_uw < 0:
        print(f"p_uw ({p_uw}) is negative. Discarding. Identifier: {identifier}")
        p_uw = float('inf')  # Set p_uw to a large value to effectively ignore the unweighted fit
        stdv_LSE_uw = float('inf')
        delta_RE_uw = float('inf')
        stdv_LSE_w = stdv_Eca_LSE_weighted((phi_0_w, alpha_w, p_w), phi, h_fit)
        delta_RE_w = delta_RE_func(alpha_w, h_fit, p_w)
    # Avoid overwriting previous declarations
    if 'stdv_LSE_uw' not in locals():
        stdv_LSE_uw = stdv_Eca_LSE_unweighted((phi_0_uw, alpha_uw, p_uw), phi, h_fit)
    if 'stdv_LSE_w' not in locals():
        stdv_LSE_w = stdv_Eca_LSE_weighted((phi_0_w, alpha_w, p_w), phi, h_fit)
    if 'delta_RE_uw' not in locals():
        delta_RE_uw = delta_RE_func(alpha_uw, h_fit, p_uw)
    if 'delta_RE_w' not in locals():
        delta_RE_w = delta_RE_func(alpha_w, h_fit, p_w)

    

    # Check if any fit within range
    # delta_RE is used for 0.5 <= p <= 2; p > 2 switches to delta_1/delta_2 (the 2.1 tolerance only applies to the safety factor)
    uw_in_range = 0.5 <= p_uw <= 2.0
    w_in_range = 0.5 <= p_w <= 2.0
    if not anamolous and (uw_in_range or w_in_range):
        #Check if both fit
        if uw_in_range and w_in_range:
            # If both fits are within range, choose the one with the smaller standard deviation
            if stdv_LSE_uw < stdv_LSE_w:
                delta_RE = delta_RE_uw
                error_phi = delta_RE
                phi_0_chosen = phi_0_uw
                p_chosen = p_uw
                stdv_chosen = stdv_LSE_uw
            else:
                delta_RE = delta_RE_w
                error_phi = delta_RE
                phi_0_chosen = phi_0_w
                p_chosen = p_w
                stdv_chosen = stdv_LSE_w
        else:
            # If only one fit is within range, choose that one
            if uw_in_range:
                delta_RE = delta_RE_uw
                error_phi = delta_RE
                phi_0_chosen = phi_0_uw
                p_chosen = p_uw
                stdv_chosen = stdv_LSE_uw
            elif w_in_range:
                delta_RE = delta_RE_w
                error_phi = delta_RE
                phi_0_chosen = phi_0_w
                p_chosen = p_w
                stdv_chosen = stdv_LSE_w
    else:
        # If neither fit, next steps depend on which side of the range p_chosen falls on.
        # p_chosen is the p value corresponding to the fit with the smallest standard deviation among valid fits.
        if 'p_chosen' not in locals():
            p_chosen = p_uw if stdv_LSE_uw < stdv_LSE_w else p_w

        if p_chosen > 2.0:
            S1_weighted_results = solve_S1(phi, h_fit, weighted=True)
            S1_unweighted_results = solve_S1(phi, h_fit, weighted=False)
            S2_weighted_results = solve_S2(phi, h_fit, weighted=True)
            S2_unweighted_results = solve_S2(phi, h_fit, weighted=False)

            delta_1_w = delta_1_func(S1_weighted_results[1], h_fit)
            delta_1_uw = delta_1_func(S1_unweighted_results[1], h_fit)
            delta_2_w = delta_2_func(S2_weighted_results[1], h_fit)
            delta_2_uw = delta_2_func(S2_unweighted_results[1], h_fit)

            #Row-wise: S1_w, S1_uw, S2_w, S2_uw. Each row holds the delta at every h (length N)
            delta_array = np.array([delta_1_w, delta_1_uw, delta_2_w, delta_2_uw])
            #Array goes (row-wise) phi_0->alpha->stdev. Column-wise: S1_w, S1_uw, S2_w, S2_uw
            data_array = np.array([[S1_weighted_results[0], S1_unweighted_results[0], S2_weighted_results[0], S2_unweighted_results[0]],
                                [S1_weighted_results[1], S1_unweighted_results[1], S2_weighted_results[1], S2_unweighted_results[1]],
                                [S1_weighted_results[2], S1_unweighted_results[2], S2_weighted_results[2], S2_unweighted_results[2]]
                                ])
            
            # Determine which solution has the smallest standard deviation
            stdv_LSE_array = data_array[2, :]
            min_stdv_index = np.argmin(stdv_LSE_array)
            error_phi = delta_array[min_stdv_index]
            phi_0_chosen = data_array[0, min_stdv_index]
            stdv_chosen = data_array[2, min_stdv_index]

        if p_chosen < 0.5:
            S1_weighted_results = solve_S1(phi, h_fit, weighted=True)
            S1_unweighted_results = solve_S1(phi, h_fit, weighted=False)
            S2_weighted_results = solve_S2(phi, h_fit, weighted=True)
            S2_unweighted_results = solve_S2(phi, h_fit, weighted=False)
            S12_weighted_results = solve_S12(phi, h_fit, weighted=True)
            S12_unweighted_results = solve_S12(phi, h_fit, weighted=False)

            delta_1_w = delta_1_func(S1_weighted_results[1], h_fit)
            delta_1_uw = delta_1_func(S1_unweighted_results[1], h_fit)
            delta_2_w = delta_2_func(S2_weighted_results[1], h_fit)
            delta_2_uw = delta_2_func(S2_unweighted_results[1], h_fit)            
            delta_12_w = delta_12_func(S12_weighted_results[1], S12_weighted_results[2], h_fit)
            delta_12_uw = delta_12_func(S12_unweighted_results[1], S12_unweighted_results[2], h_fit)

            #Row-wise: S1_w, S1_uw, S2_w, S2_uw, S12_w, S12_uw. Each row holds the delta at every h (length N)
            delta_array = np.array([delta_1_w, delta_1_uw, delta_2_w, delta_2_uw, delta_12_w, delta_12_uw])
            #Array goes (row-wise) phi_0->alpha->stdev->alpha2. Column-wise: S1_w, S1_uw, S2_w, S2_uw, S12_w, S12_uw
            data_array = np.array([[S1_weighted_results[0], S1_unweighted_results[0], S2_weighted_results[0], S2_unweighted_results[0], S12_weighted_results[0], S12_unweighted_results[0]],
                                [S1_weighted_results[1], S1_unweighted_results[1], S2_weighted_results[1], S2_unweighted_results[1], S12_weighted_results[1], S12_unweighted_results[1]],
                                [S1_weighted_results[2], S1_unweighted_results[2], S2_weighted_results[2], S2_unweighted_results[2], S12_weighted_results[3], S12_unweighted_results[3]],
                                [0,0,0,0,S12_weighted_results[2], S12_unweighted_results[2]]
                                ])
            
            # Determine which solution has the smallest standard deviation
            stdv_LSE_array = data_array[2, :]
            min_stdv_index = np.argmin(stdv_LSE_array)
            error_phi = delta_array[min_stdv_index]
            phi_0_chosen = data_array[0, min_stdv_index]
            stdv_chosen = data_array[2, min_stdv_index]

    # Fitted curve evaluated at each grid (Eqs. 20/21 third term); error_phi is signed delta_i
    phi_fit = phi_0_chosen + error_phi

    # Step 2 - find data range parameter
    range_param = Delta_phi_func(phi)

    # Step 3 - Determine safety factor
    if p_chosen >= 0.5 and p_chosen < 2.1 and stdv_chosen < range_param:
        safety_factor = 1.25
    else:
        safety_factor = 3.0


    if stdv_chosen < range_param:
        uncertainty_phi:np.ndarray = safety_factor*np.abs(error_phi) + stdv_chosen + np.abs(phi-phi_fit)
    elif stdv_chosen >= range_param:
        uncertainty_phi:np.ndarray = 3*(stdv_chosen/range_param)*(np.abs(error_phi)+stdv_chosen+np.abs(phi-phi_fit))

    return uncertainty_phi, phi_fit, stdv_chosen, safety_factor, range_param, p_chosen, error_phi







    

    
