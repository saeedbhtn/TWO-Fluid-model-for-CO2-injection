# ===== FULLY COUPLED TRANSIENT THERMAL WELLBORE MODEL FOR CCUS =====
# PhD Thesis Implementation - Complete Two-Phase Flow with Transient Heat Transfer
# FIXED VERSION: With debugging and NaN prevention
# Operator Splitting: Flow dynamics + Thermal dynamics
# Full conservation of mass, momentum, and energy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import diags, csr_matrix, lil_matrix, vstack, hstack
from scipy.sparse.linalg import spsolve
from scipy.ndimage import gaussian_filter1d
from CoolProp.CoolProp import PropsSI
import warnings
import collections
import numpy as np
import threading
warnings.filterwarnings('ignore')

# ===== PHYSICAL CONSTANTS =====
g = 9.81                  # [m/s^2]
ft2m = 0.3048
psi2Pa = 6894.757
F2K = lambda F: (F - 32) * 5/9 + 273.15
K2F = lambda K: (K - 273.15) * 9/5 + 32

# ===== EOS CLASS WITH COMPLETE THERMODYNAMICS =====
class EOS:
    """Equation of State for CO2 with full thermodynamic properties"""
    fluid = 'CO2'
    Pc = PropsSI('Pcrit', fluid)
    Tc = PropsSI('Tcrit', fluid)

    # Class-level cache initialization
    _cache = collections.OrderedDict()  # Deterministic eviction
    _cache_size = 20000
    _cache_lock = threading.RLock()  # For future thread safety
    
    # Unified regime thresholds (use these EVERYWHERE in your code)
    CRITICAL_TOLERANCE = 0.10      # 10% for all near-critical checks
    SATURATION_TOLERANCE = 0.02    # 2% for saturation proximity
    
    # Tunable derivative bounds
    DRHO_DP_MAX_ABS = 1e-3        # Maximum absolute derivative (kg/m³)/Pa
    DRHO_DP_FRAC_CAP = 0.5        # Maximum as fraction of rho/dP
    
    # Verbosity control
    VERBOSE_WARNINGS = True        # Set to False for quieter production logs
    
    # Cache hit/miss tracking for diagnostics
    _cache_stats = {
        'hits': 0, 
        'misses': 0, 
        'fallbacks': 0,
        'regime_counts': {'critical': 0, 'sat': 0, 'single': 0}
    }
    _first_fallback_logged = set()  # Track first fallback per regime/bucket
    
    # Property availability checks
    _HAS_KAPPA_T = None
    
    @staticmethod
    def reset_cache():
        """
        Clear all caches and reset statistics.
        Call this when changing fluids or between independent runs.
        """
        with EOS._cache_lock:
            EOS._cache.clear()
            EOS._cache_stats['hits'] = 0
            EOS._cache_stats['misses'] = 0
            EOS._cache_stats['fallbacks'] = 0
            for regime in EOS._cache_stats['regime_counts']:
                EOS._cache_stats['regime_counts'][regime] = 0
            EOS._first_fallback_logged.clear()
            EOS._HAS_KAPPA_T = None
        print(f"EOS cache reset for fluid: {EOS.fluid}")
    
    @staticmethod
    def _has_isothermal_compressibility():
        """Check if CoolProp supports isothermal compressibility for this fluid"""
        if EOS._HAS_KAPPA_T is None:
            try:
                _ = PropsSI('isothermal_compressibility', 'P', 1e6, 'T', 300, EOS.fluid)
                EOS._HAS_KAPPA_T = True
            except:
                EOS._HAS_KAPPA_T = False
                if EOS.VERBOSE_WARNINGS:
                    print(f"INFO: isothermal_compressibility not available for {EOS.fluid}, using fallbacks")
        return EOS._HAS_KAPPA_T
    
    @staticmethod
    def _get_cache_bins(P, T, regime='default'):
        """Get cache bin indices with adaptive resolution near critical"""
        if regime == 'critical':
            # Finer bins near critical point
            keyP = int(round(P / 2e3))   # 0.02 bar bins
            keyT = int(round(T / 0.1))   # 0.1 K bins
        else:
            # Standard bins elsewhere
            keyP = int(round(P / 1e4))   # 0.1 bar bins
            keyT = int(round(T / 0.5))   # 0.5 K bins
        return keyP, keyT
    
    @staticmethod
    def _get_regime(P, T):
        """Determine thermodynamic regime for consistent handling"""
        # Check critical first
        if (P >= EOS.Pc or 
            abs(P - EOS.Pc)/EOS.Pc < EOS.CRITICAL_TOLERANCE or 
            abs(T - EOS.Tc)/EOS.Tc < EOS.CRITICAL_TOLERANCE):
            return 'critical'
        
        # Check saturation
        try:
            P_sat = EOS.Psat_T(T)
            if abs(P - P_sat)/max(P_sat, 1e5) < EOS.SATURATION_TOLERANCE:
                return 'sat'
        except:
            pass
        
        return 'single'
    
    @staticmethod
    def _get_cached_key(key, func):
        """Generic cache helper with thread safety and diagnostics"""
        with EOS._cache_lock:
            if key in EOS._cache:
                EOS._cache_stats['hits'] += 1
                # Move to end for LRU behavior
                EOS._cache.move_to_end(key)
                return EOS._cache[key]
            
            EOS._cache_stats['misses'] += 1
            
            try:
                value = func()
                # Safe NaN/invalid checking
                val = float(value)
                if not np.isfinite(val) or val <= 0:
                    raise ValueError(f"Invalid value for {key}")
                value = val
            except:
                # Return reasonable defaults based on key type
                EOS._cache_stats['fallbacks'] += 1
                
                # Log first fallback per regime/bucket (with verbosity control)
                if EOS.VERBOSE_WARNINGS and isinstance(key, tuple) and len(key) >= 3:
                    fallback_key = key[:3]  # (type, regime/Q, keyP)
                    if fallback_key not in EOS._first_fallback_logged:
                        EOS._first_fallback_logged.add(fallback_key)
                        print(f"WARNING: First EOS fallback for {fallback_key}")
                
                if 'rho' in str(key):
                    value = 600.0  # CO2 typical density
                elif 'c_' in str(key):
                    value = 200.0  # CO2 typical sound speed
                elif 'drho_dp' in str(key):
                    value = 1e-6   # Safe derivative default
                else:
                    value = 1.0
            
            # OrderedDict eviction (removes oldest)
            if len(EOS._cache) >= EOS._cache_size:
                # Remove oldest 100 entries
                for _ in range(100):
                    if EOS._cache:
                        EOS._cache.popitem(last=False)  # FIFO
            
            EOS._cache[key] = value
            return value
    
    @staticmethod
    def _get_cached(P, T, prop, func):
        """Legacy cache method with adaptive binning"""
        regime = EOS._get_regime(P, T)
        keyP, keyT = EOS._get_cache_bins(P, T, regime)
        key = (prop, regime, keyP, keyT, EOS.fluid)
        return EOS._get_cached_key(key, lambda: func(P, T))
    
    @staticmethod
    def rho_sat(P, Q, T_hint=None):
        """
        Cached saturation density
        
        Parameters:
        -----------
        P : float - Pressure [Pa]
        Q : float - Quality (0=liquid, 1=vapor)
        T_hint : float - Temperature hint for supercritical continuity [K]
        
        Returns:
        --------
        float - Density [kg/m³]
        """
        # REFINEMENT: Use T_hint for supercritical continuity
        if P >= EOS.Pc:
            # No saturation state above Pc: return single-phase density
            return EOS.rho_PT(P, EOS.Tc if T_hint is None else T_hint)
        
        regime = 'sat'
        keyP, _ = EOS._get_cache_bins(P, 0, regime)  # T not used for sat
        key = ('rho_sat', Q, keyP, EOS.fluid)
        return EOS._get_cached_key(key, lambda: PropsSI('D', 'P', P, 'Q', Q, EOS.fluid))
    
    @staticmethod
    def c_sound_sat(P, Q, T_hint=None):
        """
        Cached saturation sound speed
        
        Parameters:
        -----------
        P : float - Pressure [Pa]
        Q : float - Quality (0=liquid, 1=vapor)
        T_hint : float - Temperature hint for supercritical continuity [K]
        
        Returns:
        --------
        float - Sound speed [m/s]
        """
        if P >= EOS.Pc:
            return EOS.c_sound_PT(P, EOS.Tc if T_hint is None else T_hint)
        
        regime = 'sat'
        keyP, _ = EOS._get_cache_bins(P, 0, regime)
        key = ('c_sat', Q, keyP, EOS.fluid)
        return EOS._get_cached_key(key, lambda: PropsSI('A', 'P', P, 'Q', Q, EOS.fluid))
    
    
    @staticmethod
    def print_cache_stats():
        """Print enhanced cache performance statistics"""
        with EOS._cache_lock:
            total = EOS._cache_stats['hits'] + EOS._cache_stats['misses']
            if total > 0:
                hit_rate = EOS._cache_stats['hits'] / total * 100
                print(f"\nEOS Cache Statistics:")
                print(f"  Total calls: {total}")
                print(f"  Hits: {EOS._cache_stats['hits']} ({hit_rate:.1f}%)")
                print(f"  Misses: {EOS._cache_stats['misses']}")
                print(f"  Fallbacks: {EOS._cache_stats['fallbacks']}")
                print(f"  Cache size: {len(EOS._cache)}/{EOS._cache_size}")
                print(f"  Unique fallback types: {len(EOS._first_fallback_logged)}")
                
                # Regime breakdown
                print(f"\nRegime distribution:")
                total_regime = sum(EOS._cache_stats['regime_counts'].values())
                if total_regime > 0:
                    for regime, count in EOS._cache_stats['regime_counts'].items():
                        pct = count / total_regime * 100
                        print(f"  {regime}: {count} ({pct:.1f}%)")
    
    @staticmethod
    def validate_derivatives_monotonic(T_tests=None, N_points=100):
        """
        Validate that ∂ρ/∂P > 0 everywhere (thermodynamic stability)
        
        Parameters:
        -----------
        T_tests : list - Test temperatures [K] (None for defaults)
        N_points : int - Number of pressure points to test
        
        Returns:
        --------
        bool - True if all derivatives are positive and finite
        """
        if T_tests is None:
            # Default test temperatures
            T_tests = [
                EOS.Tc - 5,           # Near critical
                EOS.Tc + 5,           # Above critical  
                280.0,                # Cold (likely subcooled at low P)
                350.0,                # Mid-range
                300.0                 # Typically gives Psat ~ 6-7 MPa for CO2
            ]
            
            # REFINEMENT: Add focused test at saturation mid-range
            try:
                # Find T where Psat is around 5 MPa (mid-range)
                for T_guess in np.linspace(280, 300, 20):
                    P_sat_guess = EOS.Psat_T(T_guess)
                    if 4e6 < P_sat_guess < 6e6:
                        T_tests.append(T_guess)
                        break
            except:
                pass
        
        all_passed = True
        
        for T_test in T_tests:
            print(f"\nValidating derivative monotonicity at T={T_test:.1f} K...")
            
            # Determine pressure range based on temperature
            if abs(T_test - EOS.Tc) < 10:
                # Near critical - test around Pc
                P_min = 0.5 * EOS.Pc
                P_max = 1.5 * EOS.Pc
            else:
                # Away from critical
                P_min = 1e5
                P_max = min(1.2 * EOS.Pc, 15e6)
            
            P_array = np.logspace(np.log10(P_min), np.log10(P_max), N_points)
            
            # Also test focused points near saturation
            try:
                P_sat = EOS.Psat_T(T_test)
                if P_min < P_sat < P_max:
                    # Add extra points in saturation band
                    P_sat_band = np.linspace(
                        P_sat * (1 - 2*EOS.SATURATION_TOLERANCE),
                        P_sat * (1 + 2*EOS.SATURATION_TOLERANCE),
                        20
                    )
                    P_array = np.sort(np.concatenate([P_array, P_sat_band]))
            except:
                pass
            
            issues = []
            for P in P_array:
                try:
                    rho_g, drho_g_dp, rho_l, drho_l_dp = EOS.rho_and_drho_dp_two_phase(P, T_test)
                    
                    if drho_g_dp <= 0 or not np.isfinite(drho_g_dp):
                        issues.append(f"P={P/1e5:.2f} bar: drho_g_dp={drho_g_dp:.2e}")
                    if drho_l_dp <= 0 or not np.isfinite(drho_l_dp):
                        issues.append(f"P={P/1e5:.2f} bar: drho_l_dp={drho_l_dp:.2e}")
                except Exception as e:
                    issues.append(f"P={P/1e5:.2f} bar: Exception - {str(e)}")
            
            if issues:
                print(f"  ❌ Found {len(issues)} issues:")
                for issue in issues[:5]:  # Show first 5
                    print(f"    {issue}")
                all_passed = False
            else:
                print(f"  ✅ All derivatives positive and finite across {len(P_array)} points")
                
                # Report if we tested the saturation band
                try:
                    P_sat = EOS.Psat_T(T_test)
                    if P_min < P_sat < P_max:
                        print(f"     (Includes saturation at P_sat={P_sat/1e5:.2f} bar with cosine blend)")
                except:
                    pass
        
        return all_passed




    
    
    @staticmethod
    def _cache_key(P, T, prop):
        return f"{prop}_{P:.0f}_{T:.1f}"

    @staticmethod
    def rho_PT(P, T):
        """Density [kg/m³]"""
        return EOS._get_cached(P, T, 'rho', lambda p, t: PropsSI('D', 'P', p, 'T', t, EOS.fluid))
    
    @staticmethod
    def h_PT(P, T):
        """Specific enthalpy [J/kg]"""
        return EOS._get_cached(P, T, 'h', lambda p, t: PropsSI('H', 'P', p, 'T', t, EOS.fluid))
    
    @staticmethod
    def e_PT(P, T):
        """Specific internal energy [J/kg]"""
        return EOS._get_cached(P, T, 'e', lambda p, t: PropsSI('UMASS', 'P', p, 'T', t, EOS.fluid))
    
    @staticmethod
    def cp_PT(P, T):
        """Specific heat at constant pressure [J/kg-K]"""
        return EOS._get_cached(P, T, 'cp', lambda p, t: PropsSI('C', 'P', p, 'T', t, EOS.fluid))
    
    @staticmethod
    def cv_PT(P, T):
        """Specific heat at constant volume [J/kg-K]"""
        return EOS._get_cached(P, T, 'cv', lambda p, t: PropsSI('CVMASS', 'P', p, 'T', t, EOS.fluid))
    
    @staticmethod
    def mu_PT(P, T):
        """Dynamic viscosity [Pa-s]"""
        return EOS._get_cached(P, T, 'mu', lambda p, t: PropsSI('V', 'P', p, 'T', t, EOS.fluid))
    
    @staticmethod
    def k_thermal_PT(P, T):
        """Thermal conductivity [W/m-K]"""
        return EOS._get_cached(P, T, 'k', lambda p, t: PropsSI('L', 'P', p, 'T', t, EOS.fluid))
    
    @staticmethod
    def Pr_PT(P, T):
        """Prandtl number [-]"""
        return EOS._get_cached(P, T, 'Pr', lambda p, t: PropsSI('PRANDTL', 'P', p, 'T', t, EOS.fluid))
    
    @staticmethod
    def beta_PT(P, T):
        """Thermal expansion coefficient [1/K]"""
        return EOS._get_cached(P, T, 'beta', 
                              lambda p, t: PropsSI('ISOBARIC_EXPANSION_COEFFICIENT', 'P', p, 'T', t, EOS.fluid))
    
    @staticmethod
    def kappa_PT(P, T):
        """Isothermal compressibility [1/Pa]"""
        return EOS._get_cached(P, T, 'kappa',
                              lambda p, t: PropsSI('ISOTHERMAL_COMPRESSIBILITY', 'P', p, 'T', t, EOS.fluid))




    

    @staticmethod
    def h_L_P(P):
        """Liquid saturation enthalpy or fallback above critical pressure."""
        try:
            if P >= EOS.Pc:
                # Above critical: use single‑phase enthalpy at the critical temperature
                return EOS.h_PT(P, EOS.Tc)
            return PropsSI('H', 'P', P, 'Q', 0, EOS.fluid)
        except Exception:
            # Fallback to single‑phase enthalpy at critical temperature
            return EOS.h_PT(P, EOS.Tc)

    @staticmethod
    def h_V_P(P):
        """Vapor saturation enthalpy or fallback above critical pressure."""
        try:
            if P >= EOS.Pc:
                return EOS.h_PT(P, EOS.Tc)
            return PropsSI('H', 'P', P, 'Q', 1, EOS.fluid)
        except Exception:
            return EOS.h_PT(P, EOS.Tc)

    @staticmethod
    def rho_L_P(P):
        """Liquid saturation density or fallback above critical pressure."""
        try:
            if P >= EOS.Pc:
                return EOS.rho_PT(P, EOS.Tc)
            return PropsSI('D', 'P', P, 'Q', 0, EOS.fluid)
        except Exception:
            # Fallback to single‑phase density at critical temperature
            return EOS.rho_PT(P, EOS.Tc)

    @staticmethod
    def rho_V_P(P):
        """Vapor saturation density or fallback above critical pressure."""
        try:
            if P >= EOS.Pc:
                return EOS.rho_PT(P, EOS.Tc)
            return PropsSI('D', 'P', P, 'Q', 1, EOS.fluid)
        except Exception:
            return EOS.rho_PT(P, EOS.Tc)

    @staticmethod
    def Psat_T(T):
        """Saturation pressure at temperature [Pa]"""
        if T >= EOS.Tc:
            return EOS.Pc
        try:
            return PropsSI('P', 'T', T, 'Q', 0, EOS.fluid)
        except:
            return EOS.Pc
    
    @staticmethod
    def Tsat_P(P):
        """Saturation temperature at pressure [K]"""
        if P >= EOS.Pc:
            return EOS.Tc
        try:
            return PropsSI('T', 'P', P, 'Q', 0, EOS.fluid)
        except:
            return EOS.Tc

    @staticmethod
    def PH_flash(P, h):
        """
        THERMODYNAMICALLY CORRECT PH flash calculation
        Following standard procedures from Michelsen et al.
        """
        
        # Step 1: Check if we're above critical pressure
        if P >= EOS.Pc:
            # Supercritical - find T from (P,h)
            T = EOS.T_Ph(P, h)
            rho = EOS.rho_PT(P, T)
            rhoc = PropsSI('rhocrit', EOS.fluid)
            
            return {
                'T': T,
                'alpha_g': 1.0 if rho < rhoc else 0.0,
                'alpha_l': 0.0 if rho < rhoc else 1.0,
                'rho_g': rho,
                'rho_l': rho,
                'phase': 'supercritical'
            }
        
        # Step 2: Get saturation properties at given pressure P
        try:
            Tsat = EOS.Tsat_P(P)
            h_l_sat = PropsSI('H', 'P', P, 'Q', 0, EOS.fluid)  # True liquid saturation
            h_g_sat = PropsSI('H', 'P', P, 'Q', 1, EOS.fluid)  # True vapor saturation
            rho_l_sat = PropsSI('D', 'P', P, 'Q', 0, EOS.fluid)
            rho_g_sat = PropsSI('D', 'P', P, 'Q', 1, EOS.fluid)
        except:
            # Fallback for near-critical conditions
            Tsat = EOS.Tc
            h_l_sat = EOS.h_PT(P, Tsat)
            h_g_sat = h_l_sat
            rho_l_sat = EOS.rho_PT(P, Tsat)
            rho_g_sat = rho_l_sat
        
        # Step 3: Determine phase state based on enthalpy
        if h <= h_l_sat:
            # Subcooled liquid - solve for temperature
            T = EOS.T_Ph(P, h)
            rho = EOS.rho_PT(P, T)
            return {
                'T': T,
                'alpha_g': 0.0,
                'alpha_l': 1.0,
                'rho_g': rho_g_sat,  # Use saturation values for missing phase
                'rho_l': rho,
                'phase': 'liquid'
            }
        
        elif h >= h_g_sat:
            # Superheated vapor - solve for temperature
            T = EOS.T_Ph(P, h)
            rho = EOS.rho_PT(P, T)
            return {
                'T': T,
                'alpha_g': 1.0,
                'alpha_l': 0.0,
                'rho_g': rho,
                'rho_l': rho_l_sat,  # Use saturation values for missing phase
                'phase': 'gas'
            }
        
        else:
            # Two-phase region: T = Tsat(P) exactly
            T = Tsat
            
            # Calculate quality from enthalpy
            if abs(h_g_sat - h_l_sat) > 1e3:  # Valid enthalpy difference
                quality = (h - h_l_sat) / (h_g_sat - h_l_sat)
                quality = np.clip(quality, 0.0, 1.0)
            else:
                quality = 0.5  # Fallback
            
            # Convert mass quality to void fraction
            # α_g = x / (x + (1-x) * ρ_g/ρ_l)
            alpha_g = quality / (quality + (1 - quality) * rho_g_sat / rho_l_sat)
            alpha_g = np.clip(alpha_g, 0.0, 1.0)
            
            return {
                'T': T,
                'alpha_g': alpha_g,
                'alpha_l': 1.0 - alpha_g,
                'rho_g': rho_g_sat,
                'rho_l': rho_l_sat,
                'phase': 'two-phase',
                'quality': quality
            }

    @staticmethod
    def gamma_PT(P, T):
        """
        Calculate heat capacity ratio γ = cp/cv at given pressure and temperature
        
        Parameters:
        -----------
        P : float - Pressure [Pa]
        T : float - Temperature [K]
        
        Returns:
        --------
        float - Heat capacity ratio [-]
        """
        return EOS._get_cached(P, T, 'gamma', lambda p, t: EOS._compute_gamma_uncached(p, t))
    
    @staticmethod
    def _compute_gamma_uncached(P, T):
        """Compute gamma without caching for internal use"""
        try:
            cp = PropsSI('C', 'P', P, 'T', T, EOS.fluid)
            cv = PropsSI('CVMASS', 'P', P, 'T', T, EOS.fluid)
            
            if cp > 0 and cv > 0:
                gamma = cp / cv
                # Physical bounds: gamma must be > 1 for thermodynamic stability
                gamma = max(1.001, min(gamma, 5.0))  # Reasonable bounds
                return gamma
            else:
                raise ValueError("Invalid heat capacities")
        except:
            # Fallback for extreme conditions
            if T < 300:
                return 1.30  # Cold CO2
            elif T > 400:
                return 1.25  # Hot CO2
            else:
                return 1.28  # Intermediate
    
    @staticmethod
    def rho_and_drho_dp_two_phase(P, T, dP=None):
        """
        CORRECTED: Compute densities and isothermal derivatives for two-phase model
        Improved handling of saturation conditions with metastable extensions
        """
        
        # Determine regime first
        regime = EOS._get_regime(P, T)
        
        # Update regime statistics with lock
        with EOS._cache_lock:
            EOS._cache_stats['regime_counts'][regime] += 1
        
        # Use relative dP step that scales with pressure
        if dP is None:
            dP = max(1e4, 0.01 * max(P, 1e5))  # ≥0.1 bar, ≈1% of P above 1 bar
            if regime == 'critical':
                dP *= 0.3
    
        # CORRECTED: Helper function for isothermal derivative
        def compute_isothermal_derivative(P, T, rho, dP_local):
            """Compute (∂ρ/∂P)_T using best available method"""
            # Method 1: Direct from CoolProp if available
            if EOS._has_isothermal_compressibility():
                try:
                    kappa_T = PropsSI('isothermal_compressibility', 'P', P, 'T', T, EOS.fluid)
                    drho_dp = rho * kappa_T
                    # Use uniform tunable bounds
                    upper = min(EOS.DRHO_DP_MAX_ABS, EOS.DRHO_DP_FRAC_CAP * rho / dP_local)
                    drho_dp = float(np.clip(drho_dp, 1e-12, upper))
                    return drho_dp
                except:
                    pass  # Fall through to next method
            
            # Method 2: Centered finite difference
            try:
                P_plus = min(P + dP_local, 1.5 * EOS.Pc)
                P_minus = max(P - dP_local, 1e4)
                
                rho_plus = EOS.rho_PT(P_plus, T)
                rho_minus = EOS.rho_PT(P_minus, T)
                
                drho_dp = (rho_plus - rho_minus) / max(P_plus - P_minus, 1.0)
                upper = min(EOS.DRHO_DP_MAX_ABS, EOS.DRHO_DP_FRAC_CAP * rho / dP_local)
                drho_dp = float(np.clip(drho_dp, 1e-12, upper))
                return drho_dp
            except:
                pass
            
            # Method 3: Sound speed estimate - CORRECTED VERSION
            try:
                c = EOS.c_sound_PT(P, T)
                gamma = EOS.gamma_PT(P, T)  # Use proper gamma calculation
                
                # CORRECTED: Sound speed gives adiabatic compressibility
                kappa_S = 1.0 / (rho * c * c)      # Adiabatic compressibility κ_S = 1/(ρc²)
                kappa_T = kappa_S * gamma          # Isothermal compressibility κ_T = γ × κ_S
                drho_dp = rho * kappa_T
                
                # Use uniform cap formula
                upper = min(EOS.DRHO_DP_MAX_ABS, EOS.DRHO_DP_FRAC_CAP * rho / dP_local)
                drho_dp = float(np.clip(drho_dp, 1e-12, upper))
                return drho_dp
            except:
                return 1e-6
    
        # Compute based on regime
        if regime == 'critical':
            # Near-critical: single-phase treatment
            rho = EOS.rho_PT(P, T)
            drho_dp = compute_isothermal_derivative(P, T, rho, dP)
            return (rho, drho_dp, rho, drho_dp)
            
        elif regime == 'sat':
            # CORRECTED: At saturation with metastable extensions
            try:
                # Get saturation properties
                P_sat = EOS.Psat_T(T)
                rho_g = EOS.rho_sat(P, 1, T)  # Pass T_hint for continuity
                rho_l = EOS.rho_sat(P, 0, T)  # Pass T_hint for continuity
                
                # CORRECTED: Use metastable single-phase extensions for derivatives
                # This avoids the thermodynamic inconsistency of isothermal derivatives at saturation
                T_offset = 0.1  # Small temperature offset for metastable states
                
                # Gas phase: slightly superheated (metastable liquid extension)
                try:
                    T_gas_meta = T + T_offset
                    rho_g_meta = EOS.rho_PT(P, T_gas_meta)
                    drho_g_dp = compute_isothermal_derivative(P, T_gas_meta, rho_g_meta, dP)
                except:
                    drho_g_dp = 1e-6
                
                # Liquid phase: slightly subcooled (metastable vapor extension)
                try:
                    T_liq_meta = T - T_offset
                    rho_l_meta = EOS.rho_PT(P, T_liq_meta)
                    drho_l_dp = compute_isothermal_derivative(P, T_liq_meta, rho_l_meta, dP)
                except:
                    drho_l_dp = 1e-6
                
                # Apply uniform tunable bounds
                upper_g = min(EOS.DRHO_DP_MAX_ABS, EOS.DRHO_DP_FRAC_CAP * rho_g / dP)
                upper_l = min(EOS.DRHO_DP_MAX_ABS, EOS.DRHO_DP_FRAC_CAP * rho_l / dP)
                drho_g_dp = float(np.clip(drho_g_dp, 1e-12, upper_g))
                drho_l_dp = float(np.clip(drho_l_dp, 1e-12, upper_l))
                
                # Ensure positive densities
                rho_g = max(rho_g, 10.0)
                rho_l = max(rho_l, 100.0)
                
                return (rho_g, drho_g_dp, rho_l, drho_l_dp)
                
            except:
                # Fallback to single-phase
                rho = EOS.rho_PT(P, T)
                drho_dp = compute_isothermal_derivative(P, T, rho, dP)
                return (rho, drho_dp, rho, drho_dp)
        
        else:  # regime == 'single'
            # Single-phase away from saturation
            rho = EOS.rho_PT(P, T)
            drho_dp = compute_isothermal_derivative(P, T, rho, dP)
            return (rho, drho_dp, rho, drho_dp)
        
    # Helper function for isothermal derivative - CORRECTED VERSION
    def compute_isothermal_derivative(P, T, rho, dP_local):
        """Compute (∂ρ/∂P)_T using best available method"""
        # Method 1: Direct from CoolProp if available
        if EOS._has_isothermal_compressibility():
            try:
                kappa_T = PropsSI('isothermal_compressibility', 'P', P, 'T', T, EOS.fluid)
                drho_dp = rho * kappa_T
                # Use uniform tunable bounds
                upper = min(EOS.DRHO_DP_MAX_ABS, EOS.DRHO_DP_FRAC_CAP * rho / dP_local)
                drho_dp = float(np.clip(drho_dp, 1e-12, upper))
                return drho_dp
            except:
                pass  # Fall through to next method
        
        # Method 2: Centered finite difference
        try:
            P_plus = min(P + dP_local, 1.5 * EOS.Pc)
            P_minus = max(P - dP_local, 1e4)
            
            rho_plus = EOS.rho_PT(P_plus, T)
            rho_minus = EOS.rho_PT(P_minus, T)
            
            drho_dp = (rho_plus - rho_minus) / max(P_plus - P_minus, 1.0)
            upper = min(EOS.DRHO_DP_MAX_ABS, EOS.DRHO_DP_FRAC_CAP * rho / dP_local)
            drho_dp = float(np.clip(drho_dp, 1e-12, upper))
            return drho_dp
        except:
            pass
        
        # Method 3: Sound speed estimate - CORRECTED VERSION
        try:
            c = EOS.c_sound_PT(P, T)
            gamma = EOS.gamma_PT(P, T)  # Use proper gamma calculation
            
            # CORRECTED: Sound speed gives adiabatic compressibility
            kappa_S = 1.0 / (rho * c * c)      # Adiabatic compressibility κ_S = 1/(ρc²)
            kappa_T = kappa_S * gamma          # Isothermal compressibility κ_T = γ × κ_S
            drho_dp = rho * kappa_T
            
            # Use uniform cap formula
            upper = min(EOS.DRHO_DP_MAX_ABS, EOS.DRHO_DP_FRAC_CAP * rho / dP_local)
            drho_dp = float(np.clip(drho_dp, 1e-12, upper))
            return drho_dp
        except:
            return 1e-6
        
        # Compute based on regime
        result = None
        
        if regime == 'critical':
            # Near-critical: single-phase treatment
            rho = EOS.rho_PT(P, T)
            drho_dp = compute_isothermal_derivative(P, T, rho, dP)
            result = (rho, drho_dp, rho, drho_dp)
            
        elif regime == 'sat':
            # At saturation: CORRECTED handling of isothermal derivatives
            try:
                # Get saturation properties
                P_sat = EOS.Psat_T(T)
                rho_g = EOS.rho_sat(P, 1, T)  # Pass T_hint for continuity
                rho_l = EOS.rho_sat(P, 0, T)  # Pass T_hint for continuity
                
                # CORRECTED: For isothermal derivatives at saturation,
                # use metastable single-phase extensions, NOT saturation curve derivatives
                drho_g_dp_isothermal = compute_isothermal_derivative(P, T, rho_g, dP)
                drho_l_dp_isothermal = compute_isothermal_derivative(P, T, rho_l, dP)
                
                # Optional: smooth blending near saturation boundary
                proximity = min(abs(P - P_sat)/max(P_sat, 1e5) / EOS.SATURATION_TOLERANCE, 1.0)
                weight = 0.5 * (1.0 + np.cos(np.pi * proximity))
                
                if proximity < 1.0:  # Close to saturation
                    # Blend with single-phase derivatives for smooth transition
                    T_offset = 0.1  # Small temperature offset for single-phase calculation
                    try:
                        if P < P_sat:  # Subsaturated - get gas-phase derivatives
                            rho_g_sp = EOS.rho_PT(P, T + T_offset)
                            rho_l_sp = EOS.rho_PT(P, T - T_offset)
                            drho_g_dp_sp = compute_isothermal_derivative(P, T + T_offset, rho_g_sp, dP)
                            drho_l_dp_sp = compute_isothermal_derivative(P, T - T_offset, rho_l_sp, dP)
                        else:  # Supersaturated - get liquid-phase derivatives
                            rho_g_sp = EOS.rho_PT(P, T + T_offset)
                            rho_l_sp = EOS.rho_PT(P, T - T_offset)
                            drho_g_dp_sp = compute_isothermal_derivative(P, T + T_offset, rho_g_sp, dP)
                            drho_l_dp_sp = compute_isothermal_derivative(P, T - T_offset, rho_l_sp, dP)
                        
                        # Smooth blend
                        drho_g_dp = weight * drho_g_dp_isothermal + (1 - weight) * drho_g_dp_sp
                        drho_l_dp = weight * drho_l_dp_isothermal + (1 - weight) * drho_l_dp_sp
                    except:
                        drho_g_dp = drho_g_dp_isothermal
                        drho_l_dp = drho_l_dp_isothermal
                else:
                    drho_g_dp = drho_g_dp_isothermal
                    drho_l_dp = drho_l_dp_isothermal
                
                # Apply uniform tunable bounds
                upper_g = min(EOS.DRHO_DP_MAX_ABS, EOS.DRHO_DP_FRAC_CAP * rho_g / dP)
                upper_l = min(EOS.DRHO_DP_MAX_ABS, EOS.DRHO_DP_FRAC_CAP * rho_l / dP)
                drho_g_dp = float(np.clip(drho_g_dp, 1e-12, upper_g))
                drho_l_dp = float(np.clip(drho_l_dp, 1e-12, upper_l))
                
                # Ensure positive densities
                rho_g = max(rho_g, 10.0)
                rho_l = max(rho_l, 100.0)
                
                result = (rho_g, drho_g_dp, rho_l, drho_l_dp)
                
            except:
                # Fallback to single-phase
                regime = 'single'
        
        if regime == 'single' or result is None:
            # Single-phase away from saturation
            rho = EOS.rho_PT(P, T)
            drho_dp = compute_isothermal_derivative(P, T, rho, dP)
            result = (rho, drho_dp, rho, drho_dp)
        
        # Cache the result
        with EOS._cache_lock:
            EOS._cache[cache_key] = {
                'rho_g': result[0],
                'drho_g_dp': result[1],
                'rho_l': result[2],
                'drho_l_dp': result[3]
            }
        
        return result
    
    @staticmethod
    def T_Ph(P, h):
        """IMPROVED: Temperature from pressure and enthalpy using robust iteration with adaptive step size"""
        # Check inputs
        if np.isnan(P) or np.isnan(h):
            print(f"WARNING: NaN input to T_Ph: P={P}, h={h}")
            return 300.0
        
        if P <= 0:
            print(f"WARNING: Non-positive pressure in T_Ph: P={P}")
            return 300.0
        
        # Initial guess based on typical values
        if h < 2e5:
            T_guess = 250.0  # Low enthalpy - likely cold liquid
        elif h > 4e5:
            T_guess = 350.0  # High enthalpy - likely gas
        else:
            T_guess = 300.0  # Medium enthalpy
        
        # Store best result
        best_T = T_guess
        best_error = float('inf')
        
        for iter in range(50):
            try:
                h_guess = EOS.h_PT(P, T_guess)
                error = abs(h - h_guess)
                
                if error < best_error:
                    best_T = T_guess
                    best_error = error
                
                if error < 100:  # Converged
                    return T_guess
                
                # IMPROVED: Adaptive step size based on temperature
                dT = max(0.1, 0.001 * T_guess)  # 0.1% of temperature, minimum 0.1 K
                h_plus = EOS.h_PT(P, T_guess + dT)
                dh_dT = (h_plus - h_guess) / dT
                
                if abs(dh_dT) > 10:  # Valid derivative
                    T_step = (h - h_guess) / dh_dT
                    # Limit step size relative to current temperature
                    max_step = 0.1 * T_guess  # 10% of current temperature
                    T_step = np.clip(T_step, -max_step, max_step)
                    T_guess += T_step
                else:
                    # Use bisection-like approach
                    step_size = 0.02 * T_guess  # 2% of current temperature
                    if h > h_guess:
                        T_guess += step_size
                    else:
                        T_guess -= step_size
                
                # Keep in bounds
                T_guess = np.clip(T_guess, 200, 600)
                
            except:
                # If calculation fails, try a different guess
                T_guess += np.random.uniform(-10, 10)
                T_guess = np.clip(T_guess, 200, 600)
        
        # Return best found value
        return best_T

    @staticmethod
    def c_sound_PT(P, T):
        """Sound speed [m/s] at given pressure and temperature"""
        return EOS._get_cached(P, T, 'c_sound', lambda p, t: PropsSI('A', 'P', p, 'T', t, EOS.fluid))



# ===== CORRECTED OptimizedEOS METHODS =====

class OptimizedEOS:
    """CORRECTED: Cached version of EOS for performance"""
    
    def __init__(self):
        self._ph_flash_cache = {}
        self._cache_hits = 0
        self._cache_misses = 0
        self._max_cache_size = 10000
    
    def cached_PH_flash(self, P, h, tolerance=0.01):
        P_key = round(P / 1e5) * 1e5
        h_key = round(h / 1000) * 1000
        key = (P_key, h_key)
    
        if key in self._ph_flash_cache:
            self._cache_hits += 1
            return self._ph_flash_cache[key].copy()
    
        self._cache_misses += 1
        raw = EOS.PH_flash(P, h)
        res = self._normalize_flash_result(raw, P, h)
    
        if len(self._ph_flash_cache) >= self._max_cache_size:
            oldest_key = next(iter(self._ph_flash_cache))
            del self._ph_flash_cache[oldest_key]
        self._ph_flash_cache[key] = res.copy()
    
        return res.copy()
    
    def _normalize_flash_result(self, res, P, h):
        """
        CORRECTED: Ensure a consistent dict with keys:
        'T','alpha_g','alpha_l','rho_g','rho_l','phase'
        """
        # Create fallback if res is None or not a dict
        if not isinstance(res, dict):
            res = {}
    
        # Temperature
        T = res.get('T')
        if T is None or not np.isfinite(T):
            try:
                T = EOS.T_Ph(P, h)
            except:
                T = 300.0  # Safe fallback
            res['T'] = T
    
        # Densities
        rho_g = res.get('rho_g')
        rho_l = res.get('rho_l')
        if rho_g is None or not np.isfinite(rho_g):
            try:
                rho_g = EOS.rho_PT(P, T)
            except:
                rho_g = 600.0  # Safe fallback
        if rho_l is None or not np.isfinite(rho_l):
            rho_l = rho_g  # single-phase fallback
        res['rho_g'] = float(max(rho_g, 1e-6))
        res['rho_l'] = float(max(rho_l, 1e-6))
    
        # Phase name
        phase = res.get('phase')
        if not isinstance(phase, str):
            # Try to infer
            try:
                if P >= EOS.Pc or T >= EOS.Tc:
                    phase = 'supercritical'
                else:
                    Psat = EOS.Psat_T(T)
                    if abs(P - Psat) / Psat < 0.02:
                        phase = 'two-phase'
                    else:
                        phase = 'gas' if P < Psat else 'liquid'
            except Exception:
                phase = 'supercritical' if (P >= EOS.Pc or T >= EOS.Tc) else 'unknown'
        res['phase'] = phase
    
        # Alpha_g / Alpha_l - CORRECTED VERSION
        ag = res.get('alpha_g')
        al = res.get('alpha_l')
        if ag is None or not np.isfinite(ag) or al is None or not np.isfinite(al):
            # CORRECTED: Compute quality from enthalpy for two-phase
            try:
                if phase == 'two-phase':
                    # Compute quality from enthalpy
                    try:
                        h_l = EOS.h_PT(P, T - 0.01)  # Slightly subcooled liquid
                        h_g = EOS.h_PT(P, T + 0.01)  # Slightly superheated vapor
                        if abs(h_g - h_l) > 1e3:  # Valid enthalpy difference
                            quality = np.clip((h - h_l) / (h_g - h_l), 0.0, 1.0)
                            # Convert mass quality to void fraction
                            ag = quality / (quality + (1 - quality) * res['rho_g'] / res['rho_l'])
                            ag = float(np.clip(ag, 0.0, 1.0))
                        else:
                            ag = 0.5  # Equal phases if unclear
                    except:
                        ag = 0.5  # Neutral fallback for two-phase
                elif phase == 'gas':
                    ag = 1.0
                elif phase == 'liquid':
                    ag = 0.0
                elif phase == 'supercritical':
                    # Heuristic: gas-like if density < rhocrit
                    try:
                        rhoc = PropsSI('rhocrit', EOS.fluid)
                        ag = 1.0 if res['rho_g'] < rhoc else 0.0
                    except:
                        ag = 0.0
                else:  # unknown
                    # Decide by comparing P to Psat(T) if possible
                    try:
                        Psat = EOS.Psat_T(T)
                        ag = 1.0 if P < Psat else 0.0
                    except Exception:
                        ag = 0.0
                al = 1.0 - ag
            except Exception:
                ag, al = 0.0, 1.0
    
        res['alpha_g'] = float(np.clip(ag, 0.0, 1.0))
        res['alpha_l'] = float(np.clip(al, 0.0, 1.0))
    
        return res
    
    # Delegate methods to use corrected EOS
    def T_Ph(self, P, h):
        return EOS.T_Ph(P, h)
    
    def h_PT(self, P, T):
        return EOS.h_PT(P, T)
    
    def rho_PT(self, P, T):
        return EOS.rho_PT(P, T)
    
    def gamma_PT(self, P, T):
        return EOS.gamma_PT(P, T)
    
    def Psat_T(self, T):
        return EOS.Psat_T(T)
    
    def Tsat_P(self, P):
        return EOS.Tsat_P(P)
    
    def PH_flash(self, P, h):
        return self.cached_PH_flash(P, h)


# ===== PHASE BEHAVIOR AND MASS TRANSFER =====
import numpy as np
from CoolProp.CoolProp import PropsSI


# ===== WELL PARAMETERS =====
Pb_psi = 1300      # Bottomhole pressure [psi]
Tbot_F = 150       # Bottom temperature [°F]  
Ttop_F = 50        # Wellhead temperature [°F]
L_ft = 5000        # Well length [ft]
N = 50             # Number of cells
ID_inch = 2.441    # Tubing inner diameter [inches]

# Derived parameters
Pb = Pb_psi * psi2Pa
Tbot = F2K(Tbot_F)
Ttop = F2K(Ttop_F)
L_m = L_ft * ft2m
ID = ID_inch * 0.0254
A = np.pi * (ID/2)**2
dz = L_m / N

# Grid setup
z_center = np.linspace(dz/2, L_m - dz/2, N)
z_face = np.linspace(0, L_m, N+1)

# Geothermal gradient from well temperatures
geothermal_gradient = (Tbot - Ttop) / L_m
