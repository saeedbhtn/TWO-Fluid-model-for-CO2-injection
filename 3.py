
class SolverHelperMethods:
    """Helper methods with corrected initialization and injection logic"""
    
    def __init__(self, initial_state):
        self.state = initial_state.copy()
        self.z_center = z_center  # Cell centers array (from global scope)
        self.cumulative_Q_wall = 0.0  # Track total wall heat transfer [J]
        # Ensure debug counter exists
        if not hasattr(self, 'debug_counter'):
            self.debug_counter = 0
        # Injection parameters
        self.injection_rate = 5.0  # kg/s
        self.injection_time = 60.0  # 60 seconds (1 minute)
        
        # Dynamic pump pressure configuration
        self.P_supply_min = 1200.0 * psi2Pa      # 1200 psi minimum supply pressure
        self.dP_pump_min = 200.0 * psi2Pa        # 200 psi pump margin above wellhead
        self.dP_flash_threshold = 100.0 * psi2Pa # Only flash if pressure drop exceeds this
        self.P_source_dynamic = None             # Store actual dynamic source pressure
        
        # Upstream conditions (liquid CO2 supply)
        # Set P_upstream equal to P_supply_min for consistency
        self.P_upstream = self.P_supply_min      # Use minimum supply pressure as upstream
        self.T_upstream = F2K(50)                # Cold liquid CO2
        self.h_upstream = EOS.h_PT(self.P_upstream, self.T_upstream)
        
        # Initialize thermal model
        self.thermal = TransientThermalModel(ID, geothermal_gradient, Ttop, N)
        self.thermal.initialize_temperatures(z_center)
        
        # Initialize mixing rule
        self.mixer = TemperatureMixingRule()
        
        # Parameters for mixing rule
        self.min_temperature_threshold = F2K(0)  # 0°F threshold
        
        # Conservation tracking
        self.conservation_errors = {
            'mass': [],
            'momentum': [],
            'energy': [],
            'time': []
        }
        
        # Momentum physics configuration
        self.enable_interfacial_drag = True
        self.enable_virtual_mass = False
        self.enable_mass_transfer_momentum = False   # until Γ is added to continuity
        self.Ci_interfacial = 0.8
        self.Cvm = 0.5
        self.momentum_flux_includes_pressure = False  # OPTION A: Standard CFD approach
        self.eps_momentum = 1e-12
        self.alpha_cutoff = 1e-6
        self.slip_velocity_max = 50.0  # m/s, for clamping
        
        # CRITICAL: Store geometry as instance variables
        self.ID = ID  # Inner diameter
        self.A = A    # Cross-sectional area
        self.P_w = np.pi * self.ID  # Wetted perimeter
        self.dz = dz  # Cell size
        self.L_m = L_m  # Total length
        self.g = g    # Gravity (positive downward)
        
        # Diagnostic arrays
        self.interfacial_drag_force = np.zeros(N)  # Store for diagnostics [N/m³]
        self.wall_friction_force = np.zeros(N)     # Store for diagnostics [N/m³]
        self.max_slip_history = []                 # Track maximum slip velocity
        
        self.cumulative_Q_wall = 0.0  # Track cumulative wall heat transfer        
        # Store key parameters
        
        self.L_m = L_m
        self.N = N
        self.dz = dz
        
        # Friction model parameters
        self.roughness = 0.00005  # m (commercial steel)
        # Momentum coupling diagnostics
        self.verbose_momentum = False      # Toggle for diagnostic output
        self._clip_count = 0              # Tracks velocity clipping events
        self._freeze_count_g = 0          # Tracks gas phase freeze events
        self._freeze_count_l = 0          # Tracks liquid phase freeze events
        
        print(f"\nSolver initialized:")
        print(f"  Injection rate: {self.injection_rate} kg/s")
        print(f"  Injection duration: {self.injection_time} s")
        print(f"  Upstream conditions: P={self.P_upstream/psi2Pa:.1f} psi, T={K2F(self.T_upstream):.1f}°F")
        print(f"  Upstream enthalpy: {self.h_upstream/1000:.1f} kJ/kg")
        print(f"  Strong mixing rule: Activates when T_throttled < {K2F(self.min_temperature_threshold):.1f}°F")
        print(f"  Dynamic pump: P_min={self.P_supply_min/psi2Pa:.0f} psi, dP_pump={self.dP_pump_min/psi2Pa:.0f} psi")


    def compute_interfacial_area(self, alpha_g, alpha_l, D):
        """
        Compute interfacial area concentration [1/m]
        
        Parameters:
        -----------
        alpha_g : float - Gas volume fraction
        alpha_l : float - Liquid volume fraction  
        D : float - Pipe diameter [m]
        
        Returns:
        --------
        ai : float - Interfacial area concentration [1/m]
        """
        if alpha_g < self.alpha_cutoff or alpha_l < self.alpha_cutoff:
            return 0.0
        
        # Simple closure: ai = 4*alpha_g*alpha_l/D
        ai = 4.0 * alpha_g * alpha_l / max(D, self.eps_momentum)
        
        # Cap at theoretical maximum (sphere packing)
        return min(ai, 4.0/D)

    
    def get_phase_viscosity(self, P, T, phase):
        """
        Get viscosity for specified phase
        
        Parameters:
        -----------
        P : float - Pressure [Pa]
        T : float - Temperature [K]
        phase : str - 'gas' or 'liquid'
        
        Returns:
        --------
        mu : float - Dynamic viscosity [Pa⋅s]
        """
        try:
            # For CO2, both phases use same EOS call
            mu = EOS.mu_PT(P, T)
            if np.isnan(mu) or mu <= 0:
                mu = 1e-4  # Default fallback
            return mu
        except:
            return 1e-4  # Default fallback

    
    def momentum_physics_summary(self):
        """Print summary of momentum physics configuration and performance"""
        print("\n" + "="*60)
        print("MOMENTUM PHYSICS CONFIGURATION")
        print("="*60)
        
        print("\nPhysics models:")
        print(f"  Interfacial drag: {'ENABLED' if self.enable_interfacial_drag else 'DISABLED'}")
        if self.enable_interfacial_drag:
            print(f"    Coefficient Ci = {self.Ci_interfacial}")
        
        print(f"  Virtual mass: {'ENABLED' if self.enable_virtual_mass else 'DISABLED'}")
        if self.enable_virtual_mass:
            print(f"    Coefficient Cvm = {self.Cvm}")
        
        print(f"  Mass transfer momentum: {'ENABLED' if self.enable_mass_transfer_momentum else 'DISABLED'}")
        
        print(f"\nMomentum flux definition:")
        print(f"  Includes pressure: {self.momentum_flux_includes_pressure}")
        
        print(f"\nNumerical parameters:")
        print(f"  Phase cutoff: {self.alpha_cutoff}")
        print(f"  Velocity limit: {self.slip_velocity_max} m/s")
        
        if len(self.max_slip_history) > 0:
            print(f"\nSlip velocity statistics:")
            print(f"  Final max slip: {self.max_slip_history[-1]:.3f} m/s")
            print(f"  Average max slip: {np.mean(self.max_slip_history):.3f} m/s")
            print(f"  Minimum max slip: {np.min(self.max_slip_history):.3f} m/s")
            
            # Check if slip is being damped
            if len(self.max_slip_history) > 10:
                early_avg = np.mean(self.max_slip_history[:min(10, len(self.max_slip_history))])
                recent_avg = np.mean(self.max_slip_history[-10:])
                reduction = (early_avg - recent_avg) / early_avg * 100 if early_avg > 0 else 0
                print(f"  Slip reduction: {reduction:.1f}%")
        
        print("="*60)
 

    def _compute_temperature_field(self, H_mix, state_new, state_old):
        """
        Stage B.3: Compute temperature field from enthalpy for thermal solver
        
        CRITICAL: Temperature comes ONLY from PH-flash - no direct T corrections
        """
        T_fluid = np.zeros(self.N)
        
        for i in range(self.N):
            total_mass = state_new['alpha_g_rho_g'][i] + state_new['alpha_l_rho_l'][i]
            if total_mass > 1e-10:
                h = H_mix[i] / total_mass
                # Validate enthalpy
                if np.isnan(h) or h <= 0:
                    h = state_old['h_mix'][i]
                    
                # Temperature ONLY from PH-flash (Stage B.3)
                try:
                    flash_result = self.get_phase_state(state_new['P'][i], h)
                    T_fluid[i] = flash_result['T']
                except:
                    # Fallback: use EOS T_Ph directly
                    T_fluid[i] = EOS.T_Ph(state_new['P'][i], h)
            else:
                T_fluid[i] = state_old['T'][i]
        
        return T_fluid
    
    def _compute_mass_weighted_velocity(self, state_new):
        """Compute mass-weighted mixture velocity for heat transfer"""
        u_mix = np.zeros(self.N)
        
        for i in range(self.N):
            # Get phase properties
            alpha_g = state_new['alpha_g'][i]
            alpha_l = state_new['alpha_l'][i]
            rho_g = state_new['rho_g'][i]
            rho_l = state_new['rho_l'][i]
            
            # Interpolate velocities to cell centers
            if len(state_new['u_g']) > i + 1:
                u_g_center = 0.5 * (state_new['u_g'][i] + state_new['u_g'][i+1])
                u_l_center = 0.5 * (state_new['u_l'][i] + state_new['u_l'][i+1])
            else:
                u_g_center = state_new['u_g'][min(i, len(state_new['u_g'])-1)]
                u_l_center = state_new['u_l'][min(i, len(state_new['u_l'])-1)]
            
            # Mass-weighted velocity
            mass_g = alpha_g * rho_g
            mass_l = alpha_l * rho_l
            total_mass = mass_g + mass_l + 1e-12
            
            u_mix[i] = (mass_g * u_g_center + mass_l * u_l_center) / total_mass
        
        return u_mix
    
    def _update_thermodynamics_from_enthalpy(self, state_new, H_mix_new, state_old, explicit_rhs):
        """
        Stage B.3: Update T and phase fractions from enthalpy while preserving mass
        
        ENFORCEMENT: Temperature comes ONLY from PH-flash - remove all direct T corrections
        """
        inlet = explicit_rhs.get('inlet', {'active': False})
        
        # If inlet was temperature-corrected, pre-set T0,h0 (but still flash i=0 below)
        if inlet.get('active', False) and inlet.get('was_corrected', False):
            self.update_first_node_temperature(state_new, H_mix_new, inlet)
    
        P_floor = getattr(self, 'P_floor', 1.0e5)
    
        for i in range(0, self.N):  # Process ALL cells including i=0
            total_mass = state_new['alpha_g_rho_g'][i] + state_new['alpha_l_rho_l'][i]
            if total_mass > 1e-10 and np.isfinite(total_mass):
                # Specific enthalpy from volumetric H_mix
                h_final = H_mix_new[i] / total_mass if np.isfinite(H_mix_new[i]) else state_old['h_mix'][i]
                
                # Enthalpy sanity clamp (CO2 typical range)
                if not np.isfinite(h_final):
                    h_final = state_old['h_mix'][i]
                else:
                    h_final = float(np.clip(h_final, 5.0e4, 8.0e5))  # 50-800 kJ/kg
    
                # Clamp pressure and flash
                P_i = float(state_new['P'][i])
                P_i = max(P_i, P_floor)
    
                # PH-flash for ALL thermodynamic properties (Stage B.3)
                flash = self.get_phase_state(P_i, h_final)
    
                # STAGE B.3: Temperature comes ONLY from flash - no blending or corrections
                state_new['T'][i] = float(flash['T'])
                state_new['h_mix'][i] = h_final
    
                # Densities from flash (with guards)
                rho_g = max(float(flash.get('rho_g', 0.0)), 1e-12)
                rho_l = max(float(flash.get('rho_l', 0.0)), 1e-12)
                state_new['rho_g'][i] = rho_g
                state_new['rho_l'][i] = rho_l
    
                # Phase fractions from conserved masses (preserves conservation)
                alpha_g_raw = state_new['alpha_g_rho_g'][i] / rho_g
                alpha_l_raw = state_new['alpha_l_rho_l'][i] / rho_l
                s = max(alpha_g_raw + alpha_l_raw, 1e-12)
                alpha_g = float(np.clip(alpha_g_raw / s, 0.0, 1.0))
                alpha_l = 1.0 - alpha_g
                state_new['alpha_g'][i] = alpha_g
                state_new['alpha_l'][i] = alpha_l
    
                # Stage B.3 diagnostic: Check for temperature consistency
                if getattr(self, 'debug_counter', 0) % 100 == 0:
                    Ti = state_new['T'][i]
                    if (Ti < 200.0) or (Ti > 600.0) or (not np.isfinite(Ti)):
                        print(f"  WARNING: T[{i}] = {Ti:.1f} K outside normal range (from flash)")
            else:
                # Empty/invalid cell: keep old thermodynamics
                state_new['h_mix'][i] = state_old['h_mix'][i]
                state_new['T'][i] = state_old['T'][i]
    
    def _accumulate_wall_heat(self, Q_heat, dt_effective, t):
        """
        Stage B.2: Accumulate wall heat transfer for energy conservation tracking
        
        Parameters:
        -----------
        Q_heat : array - Heat transfer rate per volume [W/m³]
        dt_effective : float - Effective time step (gamma * dt) [s]
        t : float - Current simulation time [s]
        
        Notes:
        ------
        - Q_heat > 0 means heat INTO fluid (correct for cold CO2 injection)
        - Total heat = sum(Q_heat * cell_volume * dt_effective) [J]
        - Must match exactly the heat source applied to H_mix
        """
        
        # Cell volume [m³]
        cell_volume = self.A * self.dz
        
        # Total heat transfer this stage [J]
        Q_wall_stage = np.sum(Q_heat) * cell_volume * dt_effective
        
        # Accumulate to total (used in energy conservation tracking)
        self.cumulative_Q_wall += Q_wall_stage
        
        # Periodic diagnostic (Stage B.4 validation)
        if self.debug_counter % 100 == 0:
            print(f"  Wall heat this stage: {Q_wall_stage/1e3:.3f} kJ")
            print(f"  Cumulative wall heat: {self.cumulative_Q_wall/1e6:.3f} MJ")
            
            # Stage B.4: Sign check for cold injection
            if t > 1.0:
                if self.cumulative_Q_wall > 0:
                    print(f"  ✅ Heat direction: INTO fluid (cold CO2 being warmed)")
                elif self.cumulative_Q_wall < 0:
                    print(f"  ⚠️  Heat direction: OUT of fluid (check if physical)")
                
                # Energy balance check
                expected_heat = self.injection_rate * (self.h_upstream - 2e5) * min(t, self.injection_time)
                if abs(expected_heat) > 1e6:  # Only check if significant
                    ratio = self.cumulative_Q_wall / expected_heat
                    print(f"  Energy balance ratio: {ratio:.2f} (wall heat / expected enthalpy change)")

    
    def compute_friction_factor(self, Re, D):
        """
        CORRECTED: Compute Darcy friction factor using Swamee-Jain approximation
        """
        if Re < 4000:
            # Laminar flow
            f = 64.0 / Re
        else:
            # Turbulent - use explicit Swamee-Jain approximation
            eps_D = self.roughness / D
            A = -2 * np.log10(eps_D / 3.7 + 5.74 / (Re ** 0.9))
            f = 0.25 / (A ** 2)
        
        # Safety bounds
        f = np.clip(f, 0.008, 0.08)  # Reasonable range
        return f 

    def calculate_inlet_conditions(self, t, dt):
        """
        Calculate inlet conditions with dynamic pump pressure and proper enthalpy handling
        """
        # 0) Active only during injection and with positive rate
        if (t > self.injection_time) or (self.injection_rate <= 0.0):
            return {'active': False}
    
        if t <= 1e-10:  # keep the exact initial state
            return {'active': False}
    
        # 1) Stable wellhead reference (clamped)
        P_wellhead_current  = float(self.state['P'][0])
        P_wellhead_pred     = float(self._predict_wellhead_pressure())
        P_floor             = getattr(self, 'P_floor', 1.0e5)   # NEW
        P_wellhead_ref      = max(P_floor, P_wellhead_current, P_wellhead_pred)  # NEW
    
        # 2) Dynamic supply pressure: pump maintains pressure above wellhead
        P_source_dynamic = max(
            self.P_upstream,                   # original upstream
            self.P_supply_min,                 # hard minimum (1200 psi)
            P_wellhead_ref + self.dP_pump_min  # pump margin above wellhead
        )
        self.P_source_dynamic = P_source_dynamic  # diagnostics
    
        # 3) Throttling decision (info only)
        dP_available  = P_source_dynamic - P_wellhead_ref
        will_throttle = dP_available > self.dP_flash_threshold
    
        # 4) Inlet enthalpy (isenthalpic pump)
        h_inlet = self.h_upstream
    
        # 5) Temperature from (P,h); guard EOS failure
        try:
            T_inlet_raw = self.eos_cached.T_Ph(P_wellhead_ref, h_inlet)
            if not np.isfinite(T_inlet_raw):
                raise ValueError("non-finite T_Ph")
        except Exception:
            # fallback: use previous cell temperature as guess
            T_guess = float(self.state['T'][0])
            T_inlet_raw = T_guess
    
        T_inlet_final = T_inlet_raw
        h_inlet_final = h_inlet
        was_corrected = False
    
        # 6) Enthalpy-space safety mix if T too low
        if T_inlet_raw < self.min_temperature_threshold:
            rho_cell = self.state['alpha_g_rho_g'][0] + self.state['alpha_l_rho_l'][0]
            if rho_cell > 0.0:
                h_cell = self.state['H_mix'][0] / rho_cell
            else:
                h_cell = self.eos_cached.h_PT(P_wellhead_ref, self.state['T'][0])
    
            m_injection   = max(self.injection_rate, 1e-12)          # NEW
            mixing_factor = 2.0 if t < 1.0 else 1.0
            m_wellhead    = mixing_factor * rho_cell * self.A * self.dz / max(dt, 1e-9)  # NEW
    
            h_mixed       = (m_injection * h_inlet + m_wellhead * h_cell) / (m_injection + m_wellhead)
            h_inlet_final = h_mixed
            T_inlet_final = self.eos_cached.T_Ph(P_wellhead_ref, h_mixed)
            was_corrected = True
    
            if getattr(self, 'debug_counter', 0) % 10 == 0:
                print(f"  Mixing correction: T_raw={K2F(T_inlet_raw):.1f}°F → T_mixed={K2F(T_inlet_final):.1f}°F")
    
        # 7) Phase at inlet (force liquid); guard missing keys
        flash_result = self.get_phase_state(P_wellhead_ref, h_inlet_final)
        alpha_g_inlet = 0.0
        rho_l = flash_result.get('rho_l')
        if (rho_l is None) or (not np.isfinite(rho_l)) or (rho_l <= 0):
            rho_l = self.eos_cached.rho_PT(P_wellhead_ref, T_inlet_final)
        rho_inlet = rho_l
    
        rho_g = flash_result.get('rho_g')
        if (rho_g is None) or (not np.isfinite(rho_g)) or (rho_g <= 0):
            rho_g = rho_l
    
        # 8) Velocity from mass conservation
        u_inlet = self.injection_rate / (rho_inlet * self.A)
    
        # 9) Diagnostics (only when injecting)
        if getattr(self, 'debug_counter', 0) % 10 == 0:
            print(f"\n  Inlet conditions at t={t:.2f}s:")
            print(f"    P_wellhead_ref = {P_wellhead_ref/psi2Pa:.1f} psi")
            print(f"    P_source_dynamic = {P_source_dynamic/psi2Pa:.1f} psi")
            print(f"    dP_available = {dP_available/psi2Pa:.1f} psi")
            print(f"    Will throttle: {will_throttle}")
            print(f"    T_inlet = {K2F(T_inlet_final):.1f}°F")
            print(f"    h_inlet = {h_inlet_final/1000:.1f} kJ/kg")
            print(f"    alpha_g = {alpha_g_inlet:.3f}")
            print(f"    u_inlet = {u_inlet:.2f} m/s")
    
        return {
            'active': True,
            'u_total': u_inlet,
            'alpha_g': alpha_g_inlet,
            'rho': rho_inlet,
            'rho_g': rho_g,
            'rho_l': rho_l,
            'h': h_inlet_final,
            'T': T_inlet_final,
            'P': P_wellhead_ref,
            'was_corrected': was_corrected,
            'throttled': will_throttle
        }



    def update_first_node_temperature(self, state_new, H_mix_new, inlet):
        """First node: compute T strictly from (P, h) – NO temperature blending."""
        # Mixture density at node 0
        rho0 = float(state_new['alpha_g_rho_g'][0] + state_new['alpha_l_rho_l'][0])
        if not np.isfinite(rho0) or rho0 <= 1e-12:
            return
    
        # Specific enthalpy [J/kg] from volumetric H_mix [J/m^3]
        h0 = float(H_mix_new[0]) / rho0
        if not np.isfinite(h0):
            return
    
        # Pressure floor to avoid using a transiently collapsed P
        P0 = float(state_new['P'][0])
        P0 = max(P0, getattr(self, 'P_floor', 1.0e5))
    
        # Compute temperature from (P,h); guard EOS failures
        try:
            T0 = self.eos_cached.T_Ph(P0, h0)
            if not np.isfinite(T0):
                raise ValueError("non-finite T_Ph")
        except Exception:
            # Safe fallback: keep previous T but clamp to physical range
            Tprev = float(state_new['T'][0])
            Tmin  = getattr(self, 'min_temperature_threshold', 216.6)
            T0    = np.clip(Tprev, Tmin, 450.0)
    
        state_new['h_mix'][0] = h0
        state_new['T'][0]     = T0



    
    def check_conservation(self, dt, t, state_old, flux_g, flux_l, H_flux):
        """Check local conservation of mass, momentum, and energy in each cell"""
        mass_errors = np.zeros(self.N)
        momentum_errors = np.zeros(self.N)
        energy_errors = np.zeros(self.N)
        
        for i in range(self.N):
            # === MASS CONSERVATION CHECK ===
            mass_old = state_old['alpha_g_rho_g'][i] + state_old['alpha_l_rho_l'][i]
            mass_new = self.state['alpha_g_rho_g'][i] + self.state['alpha_l_rho_l'][i]
            dmass_dt = (mass_new - mass_old) / dt
            
            # Mass flux divergence
            if i == 0:
                mass_flux_in = flux_g[0] + flux_l[0]
            else:
                mass_flux_in = (flux_g[i] + flux_l[i])
            
            if i == self.N - 1:
                mass_flux_out = flux_g[self.N] + flux_l[self.N]
            else:
                mass_flux_out = flux_g[i+1] + flux_l[i+1]
            
            div_mass_flux = (mass_flux_out - mass_flux_in) / self.dz
            mass_errors[i] = dmass_dt + div_mass_flux
            
            # === MOMENTUM CONSERVATION CHECK ===
            u_g_old = 0.5 * (state_old['u_g'][i] + state_old['u_g'][i+1])
            u_l_old = 0.5 * (state_old['u_l'][i] + state_old['u_l'][i+1])
            u_g_new = 0.5 * (self.state['u_g'][i] + self.state['u_g'][i+1])
            u_l_new = 0.5 * (self.state['u_l'][i] + self.state['u_l'][i+1])
            
            mom_g_old = state_old['alpha_g_rho_g'][i] * u_g_old
            mom_l_old = state_old['alpha_l_rho_l'][i] * u_l_old
            mom_g_new = self.state['alpha_g_rho_g'][i] * u_g_new
            mom_l_new = self.state['alpha_l_rho_l'][i] * u_l_new
            
            dmom_dt = (mom_g_new + mom_l_new - mom_g_old - mom_l_old) / dt
            
            if i > 0 and i < self.N - 1:
                mom_flux_in = mass_flux_in * 0.5 * (u_g_old + u_l_old)
                mom_flux_out = mass_flux_out * 0.5 * (u_g_new + u_l_new)
                div_mom_flux = (mom_flux_out - mom_flux_in) / self.dz
            else:
                div_mom_flux = 0
            
            if i > 0:
                dP_dz = (self.state['P'][i] - self.state['P'][i-1]) / self.dz
            else:
                dP_dz = 0
            
            expected_dmom = -dP_dz - mass_new * g
            momentum_errors[i] = dmom_dt + div_mom_flux - expected_dmom
            
            # === ENERGY CONSERVATION CHECK ===
            E_old = state_old['H_mix'][i]
            E_new = self.state['H_mix'][i]
            dE_dt = (E_new - E_old) / dt
            
            if i == 0:
                H_flux_in = H_flux[0]
            else:
                H_flux_in = H_flux[i]
            
            if i == self.N - 1:
                H_flux_out = H_flux[self.N]
            else:
                H_flux_out = H_flux[i+1]
            
            div_H_flux = (H_flux_out - H_flux_in) / self.dz
            Q_heat = self.state['Q_heat'][i] * self.dz if 'Q_heat' in self.state else 0
            energy_errors[i] = dE_dt + div_H_flux - Q_heat
        
        # Store maximum errors
        max_mass_error = np.max(np.abs(mass_errors))
        max_momentum_error = np.max(np.abs(momentum_errors))
        max_energy_error = np.max(np.abs(energy_errors))
        
        # Store for plotting
        self.conservation_errors['mass'].append(max_mass_error)
        self.conservation_errors['momentum'].append(max_momentum_error)
        self.conservation_errors['energy'].append(max_energy_error)
        self.conservation_errors['time'].append(t)
        
        # Print warnings if conservation is violated
        tolerance = 1e-3
        if max_mass_error > tolerance:
            print(f"  WARNING: Mass conservation error = {max_mass_error:.2e} kg/m³/s at t={t:.1f}s")
        if max_momentum_error > tolerance * 100:
            print(f"  WARNING: Momentum conservation error = {max_momentum_error:.2e} kg/m²/s² at t={t:.1f}s")
        if max_energy_error > tolerance * 1e6:
            print(f"  WARNING: Energy conservation error = {max_energy_error:.2e} J/m³/s at t={t:.1f}s")
        
        return mass_errors, momentum_errors, energy_errors

    def diagnose_flux_conservation(self, flux_g, flux_l, H_flux, explicit_rhs, dt, t):
        """Detailed flux conservation diagnostic - UPDATED TO USE EFFECTIVE FLUXES"""
        
        # Only run diagnostic every 20 time steps to avoid spam
        if not hasattr(self, 'diagnostic_counter'):
            self.diagnostic_counter = 0
        
        self.diagnostic_counter += 1
        if self.diagnostic_counter % 20 != 0:
            return
        
        print(f"\n🔍 FLUX CONSERVATION DIAGNOSTIC at t={t:.2f}s")
        print("=" * 60)
        
        # UPDATED: Use effective fluxes if available
        if hasattr(self, 'effective_flux_g') and self.effective_flux_g is not None:
            print("   Using EFFECTIVE (weighted) fluxes ✅")
            flux_g = self.effective_flux_g
            flux_l = self.effective_flux_l
            H_flux = self.effective_H_flux
        else:
            print("   WARNING: Using stage fluxes (not weighted) ⚠️")
            # flux_g, flux_l, H_flux remain as passed
        
        # Check flux array structure
        print("1. CHECKING FLUX ARRAY STRUCTURE:")
        print(f"   flux_g shape: {flux_g.shape} (expected: ({self.N+1},))")
        print(f"   flux_l shape: {flux_l.shape} (expected: ({self.N+1},))")
        print(f"   H_flux shape: {H_flux.shape} (expected: ({self.N+1},))")
        
        # Check for NaN in fluxes
        nan_g = np.sum(np.isnan(flux_g))
        nan_l = np.sum(np.isnan(flux_l))
        nan_H = np.sum(np.isnan(H_flux))
        
        if nan_g + nan_l + nan_H > 0:
            print(f"   🚨 NaN DETECTED: flux_g={nan_g}, flux_l={nan_l}, H_flux={nan_H}")
        else:
            print(f"   ✓ No NaN in flux arrays")
        
        # Mass flux balance
        print("\n2. MASS FLUX BALANCE:")
        total_flux_in = flux_g[0] + flux_l[0]      # kg/m²/s
        total_flux_out = flux_g[self.N] + flux_l[self.N]  # kg/m²/s
        
        print(f"   Inlet mass flux:     {total_flux_in:8.4f} kg/m²/s")
        print(f"   Outlet mass flux:    {total_flux_out:8.4f} kg/m²/s")
        
        # Check injection consistency
        inlet_conditions = explicit_rhs['inlet']
        if inlet_conditions['active']:
            expected_inlet_flux = inlet_conditions['rho'] * inlet_conditions['u_total']
            flux_error = abs(total_flux_in - expected_inlet_flux)
            print(f"   Expected inlet flux: {expected_inlet_flux:8.4f} kg/m²/s")
            print(f"   Inlet flux error:    {flux_error:8.4e} kg/m²/s")
            
            if flux_error > 1e-6:
                print(f"   🚨 INLET FLUX MISMATCH!")
            else:
                print(f"   ✓ Inlet flux consistent")
        
        # === CRITICAL DEBUG: TEMPORAL MASS ACCUMULATION ===
        print("\n4. TEMPORAL MASS ACCUMULATION:")
        
        if hasattr(self, 'previous_total_mass'):
            # 🔍 STEP-BY-STEP MASS CALCULATION DEBUG
            densities = self.state['alpha_g_rho_g'] + self.state['alpha_l_rho_l']
            total_density = np.sum(densities)
            
            # CHECK 1: Are we using the right dz?
            expected_dz = self.L_m / self.N
            actual_dz = dz  # Global dz
            
            print(f"   🔍 MASS CALCULATION STEP-BY-STEP:")
            print(f"   Densities sum: {total_density:.4f} kg/m³")
            print(f"   Area A: {A:.8f} m²")
            print(f"   Expected dz (L/N): {expected_dz:.4f} m")
            print(f"   Actual dz used: {actual_dz:.4f} m")
            print(f"   self.dz: {getattr(self, 'dz', 'NOT_SET')}")
            print(f"   Number of cells N: {self.N}")
            
            # CHECK 2: Different ways to calculate mass
            method1 = total_density * A * actual_dz  # Using global dz
            method2 = total_density * A * expected_dz  # Using L/N
            if hasattr(self, 'dz'):
                method3 = total_density * A * self.dz  # Using self.dz
            else:
                method3 = "N/A"
            
            print(f"\n   MASS CALCULATION METHODS:")
            print(f"   Method 1 (global dz): {method1:.2f} kg")
            print(f"   Method 2 (L/N): {method2:.2f} kg") 
            print(f"   Method 3 (self.dz): {method3}")
            
            # Use the most reliable method
            current_total_mass = method1  # Using global dz
            
            mass_accumulation_rate = (current_total_mass - self.previous_total_mass) / dt
            
            # Convert flux densities to flow rates
            mass_rate_in = total_flux_in * A             # kg/s
            mass_rate_out = total_flux_out * A           # kg/s  
            net_flux_rate = mass_rate_in - mass_rate_out  # kg/s
            
            accumulation_error = abs(mass_accumulation_rate - net_flux_rate)
            
            print(f"\n   ACCUMULATION VS FLUX:")
            print(f"   Mass accumulation rate: {mass_accumulation_rate:8.4f} kg/s")
            print(f"   Net flux rate:          {net_flux_rate:8.4f} kg/s")
            print(f"   - Inlet rate:           {mass_rate_in:8.4f} kg/s")
            print(f"   - Outlet rate:          {mass_rate_out:8.4f} kg/s") 
            print(f"   Accumulation error:     {accumulation_error:8.4e} kg/s")
            
            # 🚨 CHECK FOR THE 8X FACTOR
            ratio = mass_accumulation_rate / net_flux_rate if abs(net_flux_rate) > 1e-6 else 0
            print(f"\n   🔍 ERROR ANALYSIS:")
            print(f"   Ratio (accumulation/flux): {ratio:.2f}")
            
            if abs(ratio - 8.0) < 1.0:
                print(f"   🚨 FOUND THE 8X FACTOR!")
                print(f"   This suggests dz, A, or N is wrong by factor of 8")
                print(f"   Check: Is dz = {actual_dz:.4f} m correct?")
                print(f"   Check: Is A = {A:.8f} m² correct?")
                print(f"   Check: Is N = {self.N} correct?")
                
                # Additional checks
                ID_check = 2.441 * 0.0254  # Should be 0.062 m
                A_check = np.pi * (ID_check/2)**2  # Should be ~0.003 m²
                print(f"   Expected ID: {ID_check:.6f} m")
                print(f"   Expected A: {A_check:.8f} m²")
                print(f"   A ratio: {A/A_check:.2f}")
                
            elif abs(ratio - 1.0) > 0.1:
                print(f"   🚨 SIGNIFICANT ERROR FACTOR: {ratio:.2f}")
            else:
                print(f"   ✅ Ratio close to 1.0 - calculations consistent")
                if hasattr(self, 'effective_flux_g'):
                    print(f"   ✅ EFFECTIVE FLUXES WORKING CORRECTLY!")
            
            # Check if shut-in phase has phantom injection
            if not inlet_conditions['active'] and abs(mass_rate_in) > 1e-6:
                print(f"   🚨 PHANTOM INLET FLOW DURING SHUT-IN: {mass_rate_in:.6f} kg/s")
            
            if accumulation_error > 0.01:  # 0.01 kg/s tolerance
                print(f"   🚨 MASS ACCUMULATION MISMATCH!")
            else:
                print(f"   ✅ Mass accumulation consistent")
                
            self.previous_total_mass = current_total_mass
        else:
            # Initialize for next time
            self.previous_total_mass = np.sum(self.state['alpha_g_rho_g'] + self.state['alpha_l_rho_l']) * A * dz
            print(f"   Initializing mass tracking: {self.previous_total_mass:.2f} kg")
        
        # ADDITIONAL CHECK: Effective flux weighting verification
        if hasattr(self, 'stage1_flux_g') and hasattr(self, 'stage2_flux_g') and hasattr(self, 'effective_flux_g'):
            print("\n5. EFFECTIVE FLUX WEIGHTING:")
            inlet_s1 = self.stage1_flux_g[0] + self.stage1_flux_l[0]
            inlet_s2 = self.stage2_flux_g[0] + self.stage2_flux_l[0]
            inlet_eff = self.effective_flux_g[0] + self.effective_flux_l[0]
            
            expected_eff = self.gamma1 * inlet_s1 + self.gamma2 * inlet_s2
            weight_error = abs(inlet_eff - expected_eff) / (abs(expected_eff) + 1e-10)
            
            print(f"   Stage 1 inlet: {inlet_s1:.6f} kg/m²/s (γ₁={self.gamma1:.3f})")
            print(f"   Stage 2 inlet: {inlet_s2:.6f} kg/m²/s (γ₂={self.gamma2:.3f})")
            print(f"   Effective inlet: {inlet_eff:.6f} kg/m²/s")
            print(f"   Expected: {expected_eff:.6f} kg/m²/s")
            print(f"   Weighting error: {weight_error*100:.2e}%")
            
            if weight_error < 1e-10:
                print(f"   ✅ Flux weighting EXACT")
            else:
                print(f"   ⚠️  Flux weighting has error")
        
        print("=" * 60)
    
    def get_full_state(self):
        """Get complete state including all thermal layers and conservation info"""
        state = self.state.copy()
        
        # Add thermal layer temperatures
        state['T_tubing'] = self.thermal.T_tubing.copy()
        state['T_annulus'] = self.thermal.T_annulus.copy()
        state['T_casing'] = self.thermal.T_casing.copy()
        state['T_cement'] = self.thermal.T_cement.copy()
        state['T_formation'] = self.thermal.T_formation.copy()
        
        # Add heat fluxes
        state['Q_fluid_tubing'] = self.thermal.Q_fluid_tubing.copy()
        state['Q_cement_formation'] = self.thermal.Q_cement_formation.copy()
        state['h_conv'] = self.thermal.h_conv.copy()  # ADD THIS LINE

        # Add conservation errors
        if len(self.conservation_errors['time']) > 0:
            state['conservation_mass_error'] = self.conservation_errors['mass'][-1]
            state['conservation_momentum_error'] = self.conservation_errors['momentum'][-1]
            state['conservation_energy_error'] = self.conservation_errors['energy'][-1]
        
        return state

    def _predict_wellhead_pressure(self):
        """
        Predict wellhead pressure using hydrostatic balance to avoid transient artifacts
        """
        # Use cell 1 to predict cell 0 pressure
        if self.N < 2:
            return self.state['P'][0]
        
        # Get densities for cells 0 and 1
        rho_0 = self.state['alpha_g_rho_g'][0] + self.state['alpha_l_rho_l'][0]
        rho_1 = self.state['alpha_g_rho_g'][1] + self.state['alpha_l_rho_l'][1]
        
        # Face density (harmonic mean for stability)
        rho_face = 2.0 * rho_0 * rho_1 / max(rho_0 + rho_1, 1e-6)
        rho_face = max(rho_face, 100.0)  # Minimum density bound
        
        # Hydrostatic prediction
        P_predicted = self.state['P'][1] - rho_face * self.g * self.dz
        
        # Apply reasonable bounds
        P_min = 1e5  # 1 bar minimum
        P_max = 50e6  # 500 bar maximum
        
        return np.clip(P_predicted, P_min, P_max)
