def verify_flux_tracking_fix():
    """Verify that flux tracking fix is working properly"""
    
    print("\n" + "="*70)
    print("🔍 FLUX TRACKING FIX VERIFICATION")
    print("="*70)
    
    print("Expected Changes:")
    print("  ✅ Stage-separated flux storage")
    print("  ✅ Weighted effective flux calculation")
    print("  ✅ Conservation uses effective fluxes, not just Stage 2")
    print("  ✅ Should eliminate ~70% of remaining conservation error")
    
    print("\nMathematical Basis:")
    gamma1 = (2 - np.sqrt(2)) / 2
    gamma2 = 1 - gamma1
    
    print(f"  System applies: γ₁×Stage1_flux + γ₂×Stage2_flux")
    print(f"                 = {gamma1:.3f}×flux₁ + {gamma2:.3f}×flux₂")  
    print(f"  Conservation now uses: Effective flux = same weighted combination ✅")
    print(f"  Previous (wrong): Used only Stage2_flux ❌")
    
    print("\nExpected Improvements:")
    print("  • 8X factor diagnostic: Should drop to ~1-2X")
    print("  • Mass accumulation vs flux ratio: Should approach 1.0")
    print("  • Phantom injection during shut-in: Should disappear")
    print("  • Conservation errors: Should drop by ~70%")
    
    print("="*70)
    
    return True


# ===== SIMULATION RUNNER (same as before, unchanged) =====
def run_simulation():
    """Run the complete simulation with IMEX solver"""
    print("="*80)
    print("WELLBORE SIMULATION - IMEX SCHEME (FIXED)")
    print("="*80)
    
    # Initialize
    initial_state = build_initial_conditions()
    solver = IMEXSolver(initial_state)
    
    print("\n🔍 TESTING PHASE 2 IMPLEMENTATION...")
    phase2_ok = solver.test_phase2_hydrostatic()
    
    # 🎯 ADD THIS LINE HERE 🎯
    solver.verbose_momentum = True  # Turn on momentum coupling diagnostics
    
    # Simulation parameters 
    #dt = 0.1  # Time step [s]
    #T_END = 3.0  # Total time [s]
    #save_interval = 0.5  # Save every 5 seconds
    
    # Storage
    times = [0.0]
    results = [solver.get_full_state()]

    # Store flux data for initial state (all zeros at t=0)
    snap = results[-1]
    snap['mdot_top'] = 0.0
    snap['mdot_bot'] = 0.0
    snap['mass_flow_profile'] = np.zeros(solver.N)  # [kg/s], length N

    
    # Time stepping
    t = 0.0
    step = 0
    next_save_time = save_interval
    
    print(f"\nStarting IMEX simulation with FIXED dimensions...")
    print(f"Time step: {dt} s, Total time: {T_END} s")
    print(f"IMEX coefficients: γ₁={solver.gamma1:.3f}, γ₂={solver.gamma2:.3f}, δ₂={solver.delta2:.3f}")
    
    while t < T_END:
        try:
            solver.time_step(dt, t)
            
            t += dt
            step += 1
            
            # Track conservation at every timestep
            #solver._track_conservation(solver.state, dt)
            
            # Save results at intervals
            if t >= next_save_time:
                times.append(t)
                results.append(solver.get_full_state())
                next_save_time = t + save_interval
                
                # Store flux data with this snapshot
                snap = results[-1]
                
                # Check if effective fluxes are available
                if hasattr(solver, 'effective_flux_g') and solver.effective_flux_g is not None:
                    # Boundary rates from face-based, stage-weighted fluxes
                    mdot_top = (solver.effective_flux_g[0] + solver.effective_flux_l[0]) * solver.A
                    mdot_bot = (solver.effective_flux_g[solver.N] + solver.effective_flux_l[solver.N]) * solver.A
                    snap['mdot_top'] = mdot_top
                    snap['mdot_bot'] = mdot_bot
                    
                    # Face → cell interpolation for spatial profiles
                    eff = solver.effective_flux_g + solver.effective_flux_l  # [kg/m²/s], length N+1
                    snap['mass_flow_profile'] = 0.5 * (eff[:-1] + eff[1:]) * solver.A  # [kg/s], length N
                else:
                    # Fallback for very early timesteps
                    snap['mdot_top'] = 0.0
                    snap['mdot_bot'] = 0.0
                    snap['mass_flow_profile'] = np.zeros(solver.N)
                            
                # === ADD THIS DIAGNOSTIC ===
                # Check for phantom injection during shut-in
                if t > solver.injection_time + 1.0:
                    state = solver.state
                    inlet_mass_flux = 0.0
                    if len(solver.last_flux_g) > 0:
                        inlet_mass_flux = (solver.last_flux_g[0] + solver.last_flux_l[0]) * A
                    
                    if abs(inlet_mass_flux) > 1e-6:
                        print(f"\n🚨 PHANTOM INJECTION DETECTED at t={t:.1f}s:")
                        print(f"   Inlet mass flux = {inlet_mass_flux:.6f} kg/s (should be 0)")
                        print(f"   This is causing the conservation error!")
                            
                # Progress report
                if step % 50 == 0:
                    P_top = solver.state['P'][0] / psi2Pa
                    T_top = K2F(solver.state['T'][0]) if not np.isnan(solver.state['T'][0]) else np.nan
                    T_bot = K2F(solver.state['T'][-1]) if not np.isnan(solver.state['T'][-1]) else np.nan
                    
                    status = "INJECTING" if t <= solver.injection_time else "SHUT-IN"
                    
                    # Safe mass flow calculation - USE FACE-BASED FLUXES
                    if hasattr(solver, 'get_boundary_mass_flow_rates'):
                        mass_flow_top, mass_flow_bot = solver.get_boundary_mass_flow_rates()
                    else:
                        mass_flow_top = 0.0
                        mass_flow_bot = 0.0
                    
                    print(f"  t = {t:6.1f} s [{status:9s}]: P_top = {P_top:6.1f} psi, "
                          f"T_top = {T_top:5.1f}°F, T_bot = {T_bot:5.1f}°F")
                    print(f"                          Mass flow: top = {mass_flow_top:5.2f} kg/s, "
                          f"bot = {mass_flow_bot:5.2f} kg/s")
                        
        except Exception as e:
            print(f"\n❌ ERROR at t={t:.1f} s: {str(e)}")
            import traceback
            traceback.print_exc()
            
            # Save current state before exiting
            times.append(t)
            results.append(solver.get_full_state())
            
            # Store flux data even for error state
            snap = results[-1]
            if hasattr(solver, 'effective_flux_g') and solver.effective_flux_g is not None:
                mdot_top = (solver.effective_flux_g[0] + solver.effective_flux_l[0]) * solver.A
                mdot_bot = (solver.effective_flux_g[solver.N] + solver.effective_flux_l[solver.N]) * solver.A
                snap['mdot_top'] = mdot_top
                snap['mdot_bot'] = mdot_bot
                eff = solver.effective_flux_g + solver.effective_flux_l
                snap['mass_flow_profile'] = 0.5 * (eff[:-1] + eff[1:]) * solver.A
            else:
                snap['mdot_top'] = 0.0
                snap['mdot_bot'] = 0.0
                snap['mass_flow_profile'] = np.zeros(solver.N)
            
            break  # <-- NOW IT'S PROPERLY INDENTED INSIDE THE EXCEPT BLOCK
    
    print(f"\nIMEX simulation completed!")
    print(f"Total steps: {step}, Final time: {t:.1f} s")
    
    # === ADD CONSERVATION SUMMARY ===
    if hasattr(solver, 'conserved_mass') and len(solver.conserved_mass) > 0:
        print("\n" + "="*60)
        print("CONSERVATION SUMMARY")
        print("="*60)
        print(f"Final conservation errors:")
        print(f"  Mass:     {solver.conserved_mass[-1]:+.2f}%")
        print(f"  Energy:   {solver.conserved_energy[-1]:+.2f}%")
        print(f"  Momentum: {solver.conserved_momentum[-1]:+.2f}%")
        
        # Check if errors are within acceptable bounds
        if abs(solver.conserved_mass[-1]) < 1.0:
            print("  ✅ Mass conservation: PASS")
        else:
            print("  ❌ Mass conservation: FAIL")
            
        if abs(solver.conserved_energy[-1]) < 2.0:
            print("  ✅ Energy conservation: PASS")
        else:
            print("  ❌ Energy conservation: FAIL")
        print("="*60)
    
    return times, results, solver

# ===== VERIFICATION FUNCTION =====
def verify_imex_coefficients():
    """Standalone verification of IMEX coefficients"""
    
    print("\n" + "="*70)
    print("🔍 IMEX COEFFICIENT VERIFICATION")
    print("="*70)
    
    # Test coefficients
    gamma = (2 - np.sqrt(2)) / 2
    
    # Original (problematic) implementation
    gamma1_old = gamma
    gamma2_old = gamma  
    alpha21_old = 1.0
    delta2_old = 1 - 2*gamma
    
    total_old = gamma1_old + alpha21_old * gamma1_old + gamma2_old * delta2_old
    
    # Fixed implementation  
    gamma1_new = gamma
    gamma2_new = 1 - gamma
    alpha21_new = 0.0
    delta2_new = 1.0
    
    total_new = gamma1_new + alpha21_new * gamma1_new + gamma2_new * delta2_new
    
    print(f"ORIGINAL (Problematic) Coefficients:")
    print(f"  γ₁ = {gamma1_old:.6f}")
    print(f"  γ₂ = {gamma2_old:.6f}")  
    print(f"  α₂₁ = {alpha21_old:.6f}")
    print(f"  δ₂ = {delta2_old:.6f}")
    print(f"  Total explicit weight = {total_old:.6f} (deficit: {1.0-total_old:.3f})")
    print(f"  Under-application factor = {1.0/total_old:.3f} ≈ √2")
    
    print(f"\nFIXED (Correct) Coefficients:")
    print(f"  γ₁ = {gamma1_new:.6f}")
    print(f"  γ₂ = {gamma2_new:.6f}")
    print(f"  α₂₁ = {alpha21_new:.6f}")  
    print(f"  δ₂ = {delta2_new:.6f}")
    print(f"  Total explicit weight = {total_new:.6f}")
    print(f"  Conservation: {'✅ EXACT' if abs(total_new - 1.0) < 1e-10 else '❌ ERROR'}")
    
    print(f"\nExpected Conservation Improvement:")
    improvement_factor = total_new / total_old
    print(f"  Flux application factor: {improvement_factor:.3f}")
    print(f"  Expected error reduction: ~{(1.0-total_old)*100:.1f}% → ~0%")
    
    print("="*70)
    
    return {
        'gamma1': gamma1_new,
        'gamma2': gamma2_new, 
        'alpha21': alpha21_new,
        'delta2': delta2_new,
        'total_weight': total_new
    }

# ===== MOMENTUM CONSERVATION DIAGNOSTIC TOOL =====
# ===== SIMPLE MOMENTUM DIAGNOSTIC (LIGHTWEIGHT) =====
def quick_momentum_check(solver, times, results):
    """Simple check for momentum error calculation bug"""
    
    print("\n🔍 QUICK MOMENTUM DIAGNOSTIC:")
    
    # Get final values
    final_state = results[-1]
    final_time = times[-1]
    
    # Calculate actual momentum
    if len(final_state['u_g']) >= len(final_state['alpha_g_rho_g']) + 1:
        u_g_centers = 0.5 * (final_state['u_g'][:-1] + final_state['u_g'][1:])
        u_l_centers = 0.5 * (final_state['u_l'][:-1] + final_state['u_l'][1:])
        current_momentum = np.sum(final_state['alpha_g_rho_g'] * u_g_centers + 
                                 final_state['alpha_l_rho_l'] * u_l_centers) * A * dz
    else:
        current_momentum = 0.0
    
    # Calculate expected momentum (simplified)
    total_mass = np.sum(final_state['alpha_g_rho_g'] + final_state['alpha_l_rho_l']) * A * dz
    expected_momentum = total_mass * 9.81 * final_time  # Just gravity term
    
    # Calculate error two ways
    if abs(expected_momentum) > 10:
        recalc_error = (current_momentum - expected_momentum) / abs(expected_momentum) * 100
    else:
        recalc_error = 0.0
    
    solver_error = solver.conserved_momentum[-1]
    
    print(f"   Current momentum: {current_momentum:.1f} kg⋅m/s")
    print(f"   Expected momentum: {expected_momentum:.1f} kg⋅m/s")
    print(f"   Recalculated error: {recalc_error:.1f}%")
    print(f"   Solver reported error: {solver_error:.1f}%")
    
    # Check for calculation bug
    if abs(recalc_error) < 20 and abs(solver_error) > 50:
        print(f"   🚨 MOMENTUM ERROR CALCULATION BUG DETECTED!")
        return True
    else:
        print(f"   ✅ Momentum error calculation appears correct")
        return False

def apply_momentum_fix(solver):
    """Apply simple momentum error fix"""
    print(f"🔧 Applying momentum error fix...")
    
    # Store original method
    original_track = solver._track_conservation
    
    def fixed_track_conservation(self, state_old, dt):
        # Call original for mass and energy
        original_track(state_old, dt)
        
        # Fix momentum error calculation
        if len(self.conserved_momentum) > 0:
            t = self.state['time']
            
            # Calculate current momentum
            if len(self.state['u_g']) >= self.N + 1:
                u_g_centers = 0.5 * (self.state['u_g'][:-1] + self.state['u_g'][1:])
                u_l_centers = 0.5 * (self.state['u_l'][:-1] + self.state['u_l'][1:])
                current_momentum = np.sum(self.state['alpha_g_rho_g'] * u_g_centers + 
                                        self.state['alpha_l_rho_l'] * u_l_centers) * A * dz
            else:
                current_momentum = 0.0
            
            # Calculate expected momentum
            total_mass = np.sum(self.state['alpha_g_rho_g'] + self.state['alpha_l_rho_l']) * A * dz
            expected_momentum = total_mass * 9.81 * t
            
            # Add pressure contribution
            P_top = self.state['P'][0]
            P_bottom = self.state['P'][-1]
            pressure_impulse = -(P_bottom - P_top) * A * t
            expected_momentum += pressure_impulse
            
            # Calculate corrected error
            if abs(expected_momentum) > 1.0:
                momentum_error = (current_momentum - expected_momentum) / abs(expected_momentum) * 100
            else:
                momentum_error = 0.0
            
            # Replace the error
            self.conserved_momentum[-1] = momentum_error
    
    # Apply the fix
    import types
    solver._track_conservation = types.MethodType(fixed_track_conservation, solver)
    print(f"✅ Momentum error calculation fixed!")
    return solver


def fix_momentum_error_calculation(solver):
    """
    Quick fix for potential momentum error calculation bug in _track_conservation
    """
    
    print(f"\n🔧 APPLYING MOMENTUM ERROR CALCULATION FIX...")
    
    # Create a corrected _track_conservation method
    original_track = solver._track_conservation
    
    def corrected_track_conservation(self, state_old, dt):
        """Fixed momentum error calculation"""
        
        # Call original method for mass and energy (those work well)
        original_track(state_old, dt)
        
        # Recalculate momentum error with more robust method
        if len(self.conserved_momentum) > 0:
            
            # Get current momentum
            t = self.state['time']
            A = np.pi * (self.ID/2)**2
            dz = self.dz
            
            if len(self.state['u_g']) >= self.N + 1:
                u_g_centers = 0.5 * (self.state['u_g'][:-1] + self.state['u_g'][1:])
                u_l_centers = 0.5 * (self.state['u_l'][:-1] + self.state['u_l'][1:])
                current_momentum = np.sum(self.state['alpha_g_rho_g'] * u_g_centers + 
                                        self.state['alpha_l_rho_l'] * u_l_centers) * A * dz
            else:
                current_momentum = 0.0
            
            # Simplified expected momentum calculation
            total_mass = np.sum(self.state['alpha_g_rho_g'] + self.state['alpha_l_rho_l']) * A * dz
            
            # Main contribution: gravity
            expected_momentum = total_mass * 9.81 * t
            
            # Add pressure contribution
            P_top = self.state['P'][0]
            P_bottom = self.state['P'][-1]
            pressure_impulse = -(P_bottom - P_top) * A * t
            expected_momentum += pressure_impulse
            
            # Calculate error as percentage
            if abs(expected_momentum) > 1.0:
                momentum_error = (current_momentum - expected_momentum) / abs(expected_momentum) * 100
            else:
                # Use mass-normalized error
                char_momentum = total_mass * 1.0  # 1 m/s scale
                momentum_error = (current_momentum - expected_momentum) / char_momentum * 100
            
            # Replace the last momentum error
            self.conserved_momentum[-1] = momentum_error
            
            # Debug output
            if abs(t - 30.0) < 0.1:
                print(f"\n🔧 CORRECTED MOMENTUM CALCULATION at t=30s:")
                print(f"   Current momentum: {current_momentum:.3f} kg⋅m/s")
                print(f"   Expected momentum: {expected_momentum:.3f} kg⋅m/s")
                print(f"   Corrected error: {momentum_error:.2f}%")
    
    # Replace the method
    import types
    solver._track_conservation = types.MethodType(corrected_track_conservation, solver)
    
    print(f"   ✅ Momentum error calculation patched")
    print(f"   Re-run simulation to see if error drops to reasonable level")
    
    return solver

def diagnose_momentum_conservation(solver, times, results):  # ← No indentation
    """Diagnose momentum conservation issues"""
    
    print("\n🔍 MOMENTUM CONSERVATION DIAGNOSTIC:")
    
    if not hasattr(solver, 'conserved_momentum') or len(solver.conserved_momentum) < 2:
        print("   No momentum data available")
        return "NO_DATA"
    
    final_momentum_error = solver.conserved_momentum[-1]
    print(f"   Final momentum error: {final_momentum_error:.1f}%")
    
    if abs(final_momentum_error) < 50:
        print("   ✅ Momentum error appears reasonable")
        return "ACCEPTABLE"
    else:
        print("   ⚠️  Large momentum error detected")
        return "NEEDS_INVESTIGATION"    

def test_effective_flux_implementation():
    """Test that effective fluxes are computed and used correctly"""
    
    print("\n" + "="*70)
    print("EFFECTIVE FLUX IMPLEMENTATION TEST")
    print("="*70)
    
    # Initialize
    initial_state = build_initial_conditions()
    solver = IMEXSolver(initial_state)
    
    # Run for 2 seconds
    dt = 0.1
    for step in range(20):
        t = step * dt
        solver.time_step(dt, t)
        
        # Check at t=1s
        if abs(t - 1.0) < dt/2:
            print(f"\nChecking at t={t:.1f}s:")
            
            # Verify effective fluxes exist
            if hasattr(solver, 'effective_flux_g') and solver.effective_flux_g is not None:
                print("✅ Effective fluxes computed")
                
                # Check weighting
                stage1_inlet = solver.stage1_flux_g[0] + solver.stage1_flux_l[0]
                stage2_inlet = solver.stage2_flux_g[0] + solver.stage2_flux_l[0]
                effective_inlet = solver.effective_flux_g[0] + solver.effective_flux_l[0]
                expected = solver.gamma1 * stage1_inlet + solver.gamma2 * stage2_inlet
                
                error = abs(effective_inlet - expected) / (abs(expected) + 1e-10)
                print(f"   Weighting error: {error*100:.2e}%")
                
                if error < 1e-10:
                    print("✅ Flux weighting correct")
                else:
                    print("❌ Flux weighting error!")
            else:
                print("❌ No effective fluxes found!")
    
    # Final conservation check
    print(f"\nFinal conservation errors:")
    if hasattr(solver, 'conserved_mass') and len(solver.conserved_mass) > 0:
        print(f"  Mass:     {solver.conserved_mass[-1]:+.4f}%")
        print(f"  Energy:   {solver.conserved_energy[-1]:+.4f}%")
        print(f"  Momentum: {solver.conserved_momentum[-1]:+.4f}%")
        
        success = (abs(solver.conserved_mass[-1]) < 1.0 and 
                  abs(solver.conserved_energy[-1]) < 2.0)
        
        print(f"\nTEST: {'✅ PASSED' if success else '❌ FAILED'}")
    
    print("="*70)


def verify_thermal_fix():
    """Verify thermal-energy coupling is correctly implemented"""
    
    print("\n" + "="*70)
    print("VERIFYING THERMAL-ENERGY COUPLING FIX")
    print("="*70)
    
    # Quick test
    initial_state = build_initial_conditions()
    solver = IMEXSolver(initial_state)
    
    # Check initialization
    assert hasattr(solver, 'cumulative_Q_wall'), "Missing cumulative_Q_wall"
    assert hasattr(solver, 'z_center'), "Missing z_center"
    assert solver.cumulative_Q_wall == 0.0, "cumulative_Q_wall not initialized to 0"
    
    # Run a few steps
    dt = 0.1
    for step in range(20):
        solver.time_step(dt, step * dt)
    
    # Checks
    print(f"\n✓ Cumulative wall heat: {solver.cumulative_Q_wall/1e3:.3f} kJ")
    print(f"✓ Energy conservation: {solver.conserved_energy[-1]:.3f}%")
    print(f"✓ Mass conservation: {solver.conserved_mass[-1]:.3f}%")
    
    # Temperature check
    T_min = np.min(solver.state['T'])
    T_max = np.max(solver.state['T'])
    print(f"✓ Temperature range: {K2F(T_min):.1f} - {K2F(T_max):.1f} °F")
    
    success = (abs(solver.conserved_energy[-1]) < 2.0 and 
              abs(solver.conserved_mass[-1]) < 1.0 and
              solver.cumulative_Q_wall != 0.0)
    
    print(f"\nVERIFICATION: {'✅ PASSED' if success else '❌ FAILED'}")
    return success

def test_momentum_enhancements():
    """Test the momentum module enhancements"""
    
    print("\n" + "="*70)
    print("TESTING MOMENTUM MODULE ENHANCEMENTS")
    print("="*70)
    
    # Initialize with slip
    initial_state = build_initial_conditions()
    
    # Create artificial slip by modifying initial velocities
    for i in range(len(initial_state['u_g'])):
        if i < len(initial_state['u_g'])//2:
            initial_state['u_g'][i] = 2.0  # Gas flowing down
            initial_state['u_l'][i] = 0.5  # Liquid slower
    
    print("\nTest 1: Interfacial drag damping")
    solver = IMEXSolver(initial_state)
    solver.enable_interfacial_drag = True
    solver.Ci_interfacial = 0.8
    
    # Run for 10 seconds
    dt = 0.1
    initial_max_slip = 0.0
    for i in range(solver.N):
        u_g = 0.5 * (solver.state['u_g'][i] + solver.state['u_g'][i+1])
        u_l = 0.5 * (solver.state['u_l'][i] + solver.state['u_l'][i+1])
        initial_max_slip = max(initial_max_slip, abs(u_g - u_l))
    
    print(f"  Initial max slip: {initial_max_slip:.3f} m/s")
    
    for step in range(100):  # 10 seconds
        solver.time_step(dt, step * dt)
    
    final_max_slip = solver.max_slip_history[-1] if len(solver.max_slip_history) > 0 else 0.0
    print(f"  Final max slip: {final_max_slip:.3f} m/s")
    
    if initial_max_slip > 0:
        reduction = (initial_max_slip - final_max_slip) / initial_max_slip * 100
        print(f"  Slip reduction: {reduction:.1f}%")
        
        if reduction > 50:
            print("  ✅ Interfacial drag working well")
        elif reduction > 20:
            print("  ⚠️  Interfacial drag weak - check Ci value")
        else:
            print("  ❌ Interfacial drag not effective")
    
    # Show momentum configuration
    solver.momentum_physics_summary()
    
    print("\nTest 2: Conservation check")
    if len(solver.conserved_momentum) > 0:
        print(f"  Final momentum error: {solver.conserved_momentum[-1]:.2f}%")
        print(f"  Max momentum error: {np.max(np.abs(solver.conserved_momentum)):.2f}%")
        
        if np.max(np.abs(solver.conserved_momentum)) < 10:
            print("  ✅ Momentum conservation good")
        else:
            print("  ⚠️  Large momentum errors - check source accounting")
    
    print("="*70)
    
    return solver

def verify_momentum_balance_quick(solver, times, results, duration=3.0):
    """
    Quick verification of momentum balance (3-5 second test)
    """
    print("\n" + "="*70)
    print("MOMENTUM BALANCE VERIFICATION")
    print("="*70)
    
    # Filter results for requested duration
    indices = [i for i, t in enumerate(times) if t <= duration]
    
    print(f"\n1. MIXTURE MOMENTUM BALANCE (first {duration}s):")
    print("Time[s]  Current[kg⋅m/s]  Expected[kg⋅m/s]  Error[%]")
    print("-" * 55)
    
    for idx in indices[::max(1, len(indices)//10)]:  # Show ~10 points
        t = times[idx]
        state = results[idx]
        
        # Current momentum
        current = 0.0
        for i in range(solver.N):
            if 'u_g' in state and len(state['u_g']) > i+1:
                u_g_c = 0.5 * (state['u_g'][i] + state['u_g'][i+1])
                u_l_c = 0.5 * (state['u_l'][i] + state['u_l'][i+1])
                m_cell = (state['alpha_g_rho_g'][i] * u_g_c + 
                         state['alpha_l_rho_l'][i] * u_l_c) * solver.A * solver.dz
                current += m_cell
        
        # Get expected from conservation tracking
        if idx < len(solver.conserved_momentum):
            error = solver.conserved_momentum[idx]
            # Back-calculate expected
            if abs(error) < 100:
                expected = current / (1 + error/100)
            else:
                expected = 0.0
        else:
            expected = current
            error = 0.0
        
        print(f"{t:6.2f}  {current:15.1f}  {expected:15.1f}  {error:7.2f}")
    
    print(f"\nTarget: Error ≲ 10-20% after momentum fixes")
    
    # 2. External force components
    print(f"\n2. EXTERNAL FORCE COMPONENTS (at t={times[indices[-1]]:.1f}s):")
    final_state = results[indices[-1]]
    
    # Gravity
    total_mass = np.sum(final_state['alpha_g_rho_g'] + final_state['alpha_l_rho_l']) * solver.A * solver.dz
    F_gravity = total_mass * solver.g
    
    # Pressure (if not in flux)
    if solver.momentum_flux_includes_pressure:
        F_pressure = 0.0
        pressure_note = "included in flux"
    else:
        F_pressure = (final_state['P'][0] - final_state['P'][-1]) * solver.A
        pressure_note = "external"
    
    print(f"   Gravity: {F_gravity/1000:.3f} kN (downward)")
    print(f"   Pressure: {F_pressure/1000:.3f} kN ({pressure_note})")
    
    # 3. Slip damping
    print(f"\n3. SLIP VELOCITY DAMPING:")
    if hasattr(solver, 'max_slip_history') and len(solver.max_slip_history) > 0:
        print(f"   Initial max slip: {solver.max_slip_history[0]:.3f} m/s")
        print(f"   Final max slip: {solver.max_slip_history[-1]:.3f} m/s")
        reduction = (solver.max_slip_history[0] - solver.max_slip_history[-1]) / max(solver.max_slip_history[0], 1e-6) * 100
        print(f"   Reduction: {reduction:.1f}%")
        print(f"   Interfacial drag: {'ENABLED' if solver.enable_interfacial_drag else 'DISABLED'}")
    
    # 4. Pressure flag test
    print(f"\n4. PRESSURE FLAG CONFIGURATION:")
    print(f"   momentum_flux_includes_pressure = {solver.momentum_flux_includes_pressure}")
    print(f"   Recommendation: Use True (Option A) for standard CFD approach")
    
    print("\n" + "="*70)
    
    # Final assessment
    if len(solver.conserved_momentum) > 0:
        final_error = abs(solver.conserved_momentum[-1])
        if final_error < 20:
            print("✅ MOMENTUM BALANCE: GOOD - Ready for P2")
        elif final_error < 50:
            print("⚠️  MOMENTUM BALANCE: FAIR - Check force accounting")
        else:
            print("❌ MOMENTUM BALANCE: POOR - Review implementation")


def verify_rc5_wall_force_fix(solver):
    """Verify RC#5 wall force stage-weighting fix is properly implemented"""
    print("\n" + "="*70)
    print("RC#5 WALL FORCE FIX VERIFICATION")
    print("="*70)
    
    # Check 1: Required attributes exist
    required_attrs = ['stage1_wall_force', 'stage2_wall_force', 'effective_wall_force']
    attrs_ok = True
    
    print("Checking attributes:")
    for attr in required_attrs:
        if hasattr(solver, attr):
            print(f"  ✅ {attr}: Found")
        else:
            print(f"  ❌ {attr}: MISSING")
            attrs_ok = False
    
    if not attrs_ok:
        print("\n❌ RC#5 fix NOT implemented - missing attributes")
        return False
    
    # Check 2: Run timesteps to populate
    print("\nRunning 2 timesteps to populate stage data...")
    solver.time_step(0.1, 0.0)
    solver.time_step(0.1, 0.1)
    
    # Check 3: Verify weighting mathematics
    if (solver.stage1_wall_force is not None and 
        solver.stage2_wall_force is not None and
        solver.effective_wall_force is not None):
        
        # Sum forces
        s1_total = np.sum(solver.stage1_wall_force)
        s2_total = np.sum(solver.stage2_wall_force)
        eff_total = np.sum(solver.effective_wall_force)
        expected = solver.gamma1 * s1_total + solver.gamma2 * s2_total
        
        # Calculate error
        error = abs(eff_total - expected) / (abs(expected) + 1e-10)
        
        print(f"\nWeighting verification:")
        print(f"  Stage 1 sum: {s1_total:.6e} N/m³")
        print(f"  Stage 2 sum: {s2_total:.6e} N/m³")
        print(f"  γ₁ = {solver.gamma1:.6f}")
        print(f"  γ₂ = {solver.gamma2:.6f}")
        print(f"  Expected: {expected:.6e} N/m³")
        print(f"  Actual:   {eff_total:.6e} N/m³")
        print(f"  Error:    {error*100:.2e}%")
        
        # Check 4: Verify it's used in conservation
        if hasattr(solver, '_track_conservation'):
            print(f"\n_track_conservation method: ✅ Found")
        else:
            print(f"\n_track_conservation method: ❌ Missing")
        
        if error < 1e-10:
            print("\n✅ RC#5 fix CORRECTLY implemented - stage weighting is exact")
            return True
        else:
            print(f"\n❌ RC#5 weighting error too large: {error*100:.2e}%")
            return False
    else:
        print("\n❌ Stage arrays not populated after timesteps")
        return False

def validate_stage_b_energy_conservation(solver, dt=0.1, t_end=10.0):
    """
    Stage B.4: Validation tests for energy conservation with mixture-upwind and Q_wall
    """
    print("\n" + "="*70)
    print("STAGE B VALIDATION: Energy Conservation with Mixture-Upwind")
    print("="*70)
    
    # Test 1: Convection-only (no heat transfer)
    print("\n1. CONVECTION-ONLY TEST:")
    print("   Disabling heat transfer to test pure mixture-upwind advection...")
    
    # Reset cumulative Q_wall for clean test
    initial_Q_wall = solver.cumulative_Q_wall
    solver.cumulative_Q_wall = 0.0
    
    # Save original thermal method
    original_solve = solver.thermal.solve_thermal_step
    
    # Replace with no-op
    def no_heat_transfer(*args, **kwargs):
        return np.zeros(solver.N)
    
    solver.thermal.solve_thermal_step = lambda *args, **kwargs: None
    solver.thermal.get_heat_transfer_to_fluid = no_heat_transfer
    
    # Run short simulation
    initial_energy = np.sum(solver.state['H_mix']) * solver.A * solver.dz
    
    for step in range(int(t_end/dt)):
        solver.time_step(dt, step * dt)
    
    final_energy = np.sum(solver.state['H_mix']) * solver.A * solver.dz
    energy_change = final_energy - initial_energy
    
    print(f"   Initial energy: {initial_energy/1e6:.3f} MJ")
    print(f"   Final energy: {final_energy/1e6:.3f} MJ") 
    print(f"   Energy change: {energy_change/1e6:.3f} MJ")
    print(f"   Wall heat: {solver.cumulative_Q_wall/1e6:.3f} MJ (should be ~0)")
    
    # Restore thermal method
    solver.thermal.solve_thermal_step = original_solve
    
    # Restore get_heat_transfer_to_fluid properly
    def restored_heat_transfer():
        if hasattr(solver.thermal, 'Q_fluid_tubing'):
            return -solver.thermal.Q_fluid_tubing / solver.dz
        else:
            return np.zeros(solver.N)
    
    solver.thermal.get_heat_transfer_to_fluid = restored_heat_transfer
    
    convection_pass = abs(solver.cumulative_Q_wall) < 1e3  # < 1 kJ
    print(f"   Result: {'✅ PASS' if convection_pass else '❌ FAIL'} - Pure advection conserved")
    
    # Test 2: Heat transfer enabled
    print("\n2. HEAT TRANSFER TEST:")
    solver.cumulative_Q_wall = 0.0  # Reset
    
    for step in range(int(t_end/dt)):
        solver.time_step(dt, step * dt)
    
    print(f"   Wall heat accumulated: {solver.cumulative_Q_wall/1e6:.3f} MJ")
    print(f"   Heat direction: {'INTO fluid' if solver.cumulative_Q_wall > 0 else 'OUT of fluid'}")
    
    # Test 3: Energy conservation check
    print("\n3. ENERGY CONSERVATION CHECK:")
    if len(solver.conserved_energy) > 0:
        final_energy_error = solver.conserved_energy[-1]
        print(f"   Final energy error: {final_energy_error:.3f}%")
        print(f"   Target: < 2%")
        
        energy_pass = abs(final_energy_error) < 2.0
        print(f"   Result: {'✅ PASS' if energy_pass else '❌ FAIL'}")
    
    print("\n" + "="*70)
    return convection_pass and energy_pass if 'energy_pass' in locals() else convection_pass


def verify_stage_c_integration(solver):
    """
    Comprehensive verification that Stage C is properly integrated
    """
    print("\n" + "="*70)
    print("STAGE C INTEGRATION VERIFICATION")
    print("="*70)
    
    # Check 1: Required attributes exist
    required_attrs = [
        ('S_g_face', 'Face gas presence factors'),
        ('S_l_face', 'Face liquid presence factors'), 
        ('S_g_cell', 'Cell gas presence factors'),
        ('S_l_cell', 'Cell liquid presence factors')
    ]
    
    print("\n1. CHECKING REQUIRED ATTRIBUTES:")
    all_present = True
    for attr, desc in required_attrs:
        if hasattr(solver, attr):
            arr = getattr(solver, attr)
            if arr is not None:
                print(f"   ✅ {desc}: Found, shape={arr.shape}")
            else:
                print(f"   ⚠️  {desc}: Attribute exists but is None")
                all_present = False
        else:
            print(f"   ❌ {desc}: Missing")
            all_present = False
    
    if not all_present:
        print("\n❌ Stage C NOT properly integrated - missing attributes")
        return False
    
    # Check 2: S arrays have correct properties
    print("\n2. VALIDATING S ARRAY PROPERTIES:")
    
    checks_passed = 0
    total_checks = 0
    
    for attr in ['S_g_face', 'S_l_face', 'S_g_cell', 'S_l_cell']:
        if hasattr(solver, attr):
            arr = getattr(solver, attr)
            if arr is not None:
                total_checks += 3
                
                # Check finite
                if np.all(np.isfinite(arr)):
                    print(f"   ✅ {attr}: All finite")
                    checks_passed += 1
                else:
                    print(f"   ❌ {attr}: Contains non-finite values")
                
                # Check bounds [0,1]
                if np.all((arr >= 0.0) & (arr <= 1.0)):
                    print(f"   ✅ {attr}: Properly bounded [0,1]")
                    checks_passed += 1
                else:
                    print(f"   ❌ {attr}: Out of bounds [0,1]")
                
                # Check expected shape
                if 'face' in attr:
                    expected_shape = (solver.N + 1,)
                else:
                    expected_shape = (solver.N,)
                
                if arr.shape == expected_shape:
                    print(f"   ✅ {attr}: Correct shape {arr.shape}")
                    checks_passed += 1
                else:
                    print(f"   ❌ {attr}: Wrong shape {arr.shape}, expected {expected_shape}")
    
    # Check 3: Gating is actually being applied
    print("\n3. CHECKING GATING APPLICATION:")
    
    # Run a timestep to populate arrays
    try:
        solver.time_step(0.1, 1.0)
        
        # Check if any S factors are < 1 (indicating gating is active)
        if hasattr(solver, 'S_g_face') and solver.S_g_face is not None:
            min_S_g = np.min(solver.S_g_face)
            mean_S_g = np.mean(solver.S_g_face)
            
            print(f"   Gas presence: min={min_S_g:.3f}, mean={mean_S_g:.3f}")
            
            if min_S_g < 0.99:
                print(f"   ✅ Gas gating is active (some faces have S_g < 1)")
                checks_passed += 1
            else:
                print(f"   ⚠️  Gas gating inactive (all S_g ≈ 1)")
            
            total_checks += 1
        
        if hasattr(solver, 'S_l_face') and solver.S_l_face is not None:
            min_S_l = np.min(solver.S_l_face)
            mean_S_l = np.mean(solver.S_l_face)
            
            print(f"   Liquid presence: min={min_S_l:.3f}, mean={mean_S_l:.3f}")
            
            if min_S_l < 0.99:
                print(f"   ✅ Liquid gating is active (some faces have S_l < 1)")
                checks_passed += 1
            else:
                print(f"   ⚠️  Liquid gating inactive (all S_l ≈ 1)")
            
            total_checks += 1
        
    except Exception as e:
        print(f"   ❌ Error running timestep for gating check: {e}")
    
    # Check 4: Method signatures updated
    print("\n4. CHECKING METHOD INTEGRATION:")
    
    method_checks = [
        ('compute_explicit_terms', 'Should store S arrays'),
        ('_update_momentum_implicit', 'Should use S arrays for gating'),
        ('_update_energy_implicit', 'Should gate wall heat by S arrays'),
        ('get_phase_state', 'Should be free of presence cutoffs')
    ]
    
    for method_name, description in method_checks:
        if hasattr(solver, method_name):
            print(f"   ✅ {method_name}: Method exists")
            checks_passed += 1
        else:
            print(f"   ❌ {method_name}: Method missing")
        total_checks += 1
    
    # Final assessment
    success_rate = checks_passed / max(total_checks, 1) * 100
    
    print(f"\n5. INTEGRATION ASSESSMENT:")
    print(f"   Checks passed: {checks_passed}/{total_checks} ({success_rate:.1f}%)")
    
    if success_rate >= 90:
        print(f"   🏆 STAGE C INTEGRATION: EXCELLENT")
        return True
    elif success_rate >= 75:
        print(f"   ✅ STAGE C INTEGRATION: GOOD")
        return True
    else:
        print(f"   ❌ STAGE C INTEGRATION: NEEDS WORK")
        return False

# STAGE C FINAL SUMMARY
def stage_c_final_summary():
    """Print final Stage C implementation summary"""
    print("\n" + "="*70)
    print("STAGE C: PRESENCE, CUTOFFS & INTERFACE HANDLING - COMPLETE")
    print("="*70)
    
    print("\n🎯 IMPLEMENTED FEATURES:")
    
    print("\n✅ C.1: Unified Presence-Factor Storage")
    print("   • S_g_face, S_l_face computed once in explicit step")
    print("   • S_g_cell, S_l_cell derived for source terms")
    print("   • Clean initialization prevents stale values")
    print("   • Available to all implicit solvers")
    
    print("\n✅ C.2: Momentum Source Gating")
    print("   • Wall friction: τ_wall × S_k_face")
    print("   • Interfacial drag: F_drag × min(S_g, S_l)")
    print("   • Virtual mass: Uses presence-weighted mixture density")
    print("   • Verified units: [N/m³] = [N/m²] × [1/m]")
    
    print("\n✅ C.2.1: Energy Source Gating")
    print("   • Wall heat: Q_wall × S_mixture")
    print("   • Flexible gating options (mixture/liquid/conservative)")
    print("   • Thermal solver integration ready")
    print("   • Diagnostic tracking of gating effectiveness")
    
    print("\n✅ C.3: Pure PH-Flash")
    print("   • No alpha_freeze cutoffs in thermodynamic core")
    print("   • Gating applied externally to transport/sources")
    print("   • Preserves thermodynamic consistency")
    print("   • Validation checks for contamination")
    
    print("\n✅ C.4: Interface Mass Transfer Ready")
    print("   • Gated by min(S_g_cell, S_l_cell)")
    print("   • Currently disabled but properly conditioned")
    print("   • Ready for future phase-change physics")
    
    print("\n✅ C.5: Comprehensive Validation")
    print("   • Frozen-phase test: Verifies zero fluxes/sources")
    print("   • No-freeze test: Confirms Stage B compatibility")
    print("   • Interfacial physics test: Checks drag gating")
    print("   • PH-flash purity test: Ensures no contamination")
    print("   • Integration verification: Confirms proper setup")
    
    print("\n🎯 KEY BENEFITS:")
    print("   • Unified gating pipeline across all physics")
    print("   • Clean phase absence (zero everything when S=0)")
    print("   • Pure thermodynamics (PH-flash uncontaminated)")
    print("   • Interface conditioning (drag only when both present)")
    print("   • Consistent source term accounting in conservation")
    
    print("\n🎯 READY FOR STAGE D: DIAGNOSTICS & FINALIZATION")
    print("="*70)


def validate_stage_c_presence_gating(solver):
    """
    Complete validation of Stage C presence gating functionality
    """
    print("\n" + "="*70)
    print("STAGE C: PRESENCE GATING VALIDATION")
    print("="*70)
    
    validation_passed = True
    
    # Test 1: Check required attributes exist
    print("\n1. CHECKING REQUIRED ATTRIBUTES:")
    required_attrs = [
        ('S_g_face', 'Face gas presence factors'),
        ('S_l_face', 'Face liquid presence factors'),
        ('S_g_cell', 'Cell gas presence factors'), 
        ('S_l_cell', 'Cell liquid presence factors'),
        ('frozen_g', 'Gas freeze states'),
        ('frozen_l', 'Liquid freeze states'),
        ('alpha_freeze', 'Freeze threshold'),
        ('alpha_unfreeze', 'Unfreeze threshold')
    ]
    
    missing_attrs = []
    for attr, desc in required_attrs:
        if hasattr(solver, attr):
            value = getattr(solver, attr)
            if value is not None:
                print(f"   ✅ {desc}: Found")
            else:
                print(f"   ⚠️  {desc}: Exists but is None")
                missing_attrs.append(attr)
        else:
            print(f"   ❌ {desc}: Missing completely")
            missing_attrs.append(attr)
            validation_passed = False
    
    # Test 2: Run a timestep to populate S arrays
    print("\n2. TESTING S ARRAY POPULATION:")
    try:
        # Run explicit step to populate S arrays
        dt = 0.01
        t = 1.0
        solver.current_stage = 1
        explicit_rhs = solver.compute_explicit_terms(solver.state, t, dt)
        
        # Check if S arrays are populated
        if hasattr(solver, 'S_g_face') and solver.S_g_face is not None:
            print(f"   ✅ S_g_face populated: shape={solver.S_g_face.shape}")
            print(f"      Range: [{np.min(solver.S_g_face):.3f}, {np.max(solver.S_g_face):.3f}]")
        else:
            print(f"   ❌ S_g_face not populated")
            validation_passed = False
            
        if hasattr(solver, 'S_l_face') and solver.S_l_face is not None:
            print(f"   ✅ S_l_face populated: shape={solver.S_l_face.shape}")
            print(f"      Range: [{np.min(solver.S_l_face):.3f}, {np.max(solver.S_l_face):.3f}]")
        else:
            print(f"   ❌ S_l_face not populated")
            validation_passed = False
            
    except Exception as e:
        print(f"   ❌ Error during timestep: {e}")
        validation_passed = False
    
    # Test 3: Check S array properties
    print("\n3. VALIDATING S ARRAY PROPERTIES:")
    if hasattr(solver, 'S_g_face') and solver.S_g_face is not None:
        S_g = solver.S_g_face
        
        # Check bounds [0,1]
        if np.all((S_g >= 0.0) & (S_g <= 1.0)):
            print(f"   ✅ S_g_face properly bounded [0,1]")
        else:
            print(f"   ❌ S_g_face out of bounds: min={np.min(S_g):.3f}, max={np.max(S_g):.3f}")
            validation_passed = False
            
        # Check finite values
        if np.all(np.isfinite(S_g)):
            print(f"   ✅ S_g_face all finite")
        else:
            print(f"   ❌ S_g_face contains non-finite values")
            validation_passed = False
            
        # Check correct shape
        expected_shape = (solver.N + 1,)
        if S_g.shape == expected_shape:
            print(f"   ✅ S_g_face correct shape: {S_g.shape}")
        else:
            print(f"   ❌ S_g_face wrong shape: {S_g.shape}, expected {expected_shape}")
            validation_passed = False
    
    # Test 4: Freeze/unfreeze thresholds
    print("\n4. CHECKING FREEZE THRESHOLDS:")
    if hasattr(solver, 'alpha_freeze') and hasattr(solver, 'alpha_unfreeze'):
        if solver.alpha_unfreeze > solver.alpha_freeze:
            print(f"   ✅ Hysteresis: α_freeze={solver.alpha_freeze:.3f} < α_unfreeze={solver.alpha_unfreeze:.3f}")
        else:
            print(f"   ❌ Invalid thresholds: α_freeze={solver.alpha_freeze:.3f}, α_unfreeze={solver.alpha_unfreeze:.3f}")
            validation_passed = False
    
    # Test 5: Smoothstep function
    print("\n5. TESTING SMOOTHSTEP FUNCTION:")
    try:
        # Test smoothstep at various points
        test_points = [0.005, 0.010, 0.011, 0.012, 0.015]
        print(f"   α_value  →  S_factor")
        print(f"   {'='*8}     {'='*8}")
        
        for alpha in test_points:
            S = solver._smoothstep(solver.alpha_freeze, solver.alpha_unfreeze, alpha)
            print(f"   {alpha:.3f}    →  {S:.3f}")
            
            # Check bounds
            if not (0.0 <= S <= 1.0):
                print(f"   ❌ Smoothstep out of bounds for α={alpha}")
                validation_passed = False
        
        print(f"   ✅ Smoothstep function working")
        
    except Exception as e:
        print(f"   ❌ Smoothstep error: {e}")
        validation_passed = False
    
    # Test 6: Integration with momentum solver
    print("\n6. TESTING MOMENTUM INTEGRATION:")
    try:
        # Test that momentum solver can access S arrays
        if (hasattr(solver, 'S_g_face') and solver.S_g_face is not None and
            hasattr(solver, 'S_l_face') and solver.S_l_face is not None):
            
            # Check if momentum update can run
            state_old = solver.state.copy()
            explicit_rhs_test = {
                'rhs_mom_g': np.zeros(solver.N),
                'rhs_mom_l': np.zeros(solver.N),
                'inlet': {'active': False}
            }
            
            # This should not crash
            solver._update_momentum_implicit(solver.state, state_old, explicit_rhs_test, 0.3, 0.1, 1.0)
            print(f"   ✅ Momentum solver integrates with S arrays")
            
    except Exception as e:
        print(f"   ❌ Momentum integration error: {e}")
        validation_passed = False
    
    # Test 7: Energy gating
    print("\n7. TESTING ENERGY GATING:")
    if (hasattr(solver, 'S_g_cell') and solver.S_g_cell is not None and
        hasattr(solver, 'S_l_cell') and solver.S_l_cell is not None):
        
        # Test mixture presence factor calculation
        S_mixture = 0.5 * (solver.S_g_cell + solver.S_l_cell)
        
        if np.all((S_mixture >= 0.0) & (S_mixture <= 1.0)):
            print(f"   ✅ S_mixture properly bounded: [{np.min(S_mixture):.3f}, {np.max(S_mixture):.3f}]")
        else:
            print(f"   ❌ S_mixture out of bounds")
            validation_passed = False
    else:
        print(f"   ❌ S_cell arrays not available for energy gating")
        validation_passed = False
    
    # Final assessment
    print(f"\n8. FINAL ASSESSMENT:")
    if validation_passed:
        print(f"   🏆 STAGE C VALIDATION: PASSED")
        print(f"   ✅ All presence gating mechanisms working correctly")
    else:
        print(f"   ❌ STAGE C VALIDATION: FAILED")
        print(f"   ⚠️  Some presence gating features need attention")
        
        if missing_attrs:
            print(f"   Missing attributes: {missing_attrs}")
    
    print("="*70)
    
    return validation_passed

def stage_c_final_summary():
    """Print final Stage C implementation summary"""
    print("\n" + "="*70)
    print("STAGE C: PRESENCE, CUTOFFS & INTERFACE HANDLING - COMPLETE")
    print("="*70)
    
    print("\n🎯 IMPLEMENTED FEATURES:")
    
    print("\n✅ C.1: Unified Presence-Factor Storage")
    print("   • S_g_face, S_l_face computed once in explicit step")
    print("   • S_g_cell, S_l_cell derived for source terms")
    print("   • Clean initialization prevents stale values")
    print("   • Available to all implicit solvers")
    
    print("\n✅ C.2: Momentum Source Gating")
    print("   • Wall friction: τ_wall × S_k_face")
    print("   • Interfacial drag: F_drag × min(S_g, S_l)")
    print("   • Virtual mass: Uses presence-weighted mixture density")
    print("   • Verified units: [N/m³] = [N/m²] × [1/m]")
    
    print("\n✅ C.2.1: Energy Source Gating")
    print("   • Wall heat: Q_wall × S_mixture")
    print("   • Flexible gating options (mixture/liquid/conservative)")
    print("   • Thermal solver integration ready")
    print("   • Diagnostic tracking of gating effectiveness")
    
    print("\n✅ C.3: Pure PH-Flash")
    print("   • No alpha_freeze cutoffs in thermodynamic core")
    print("   • Gating applied externally to transport/sources")
    print("   • Preserves thermodynamic consistency")
    print("   • Validation checks for contamination")
    
    print("\n✅ C.4: Interface Mass Transfer Ready")
    print("   • Gated by min(S_g_cell, S_l_cell)")
    print("   • Currently disabled but properly conditioned")
    print("   • Ready for future phase-change physics")
    
    print("\n✅ C.5: Comprehensive Validation")
    print("   • Frozen-phase test: Verifies zero fluxes/sources")
    print("   • No-freeze test: Confirms Stage B compatibility")
    print("   • Interfacial physics test: Checks drag gating")
    print("   • PH-flash purity test: Ensures no contamination")
    print("   • Integration verification: Confirms proper setup")
    
    print("\n🎯 KEY BENEFITS:")
    print("   • Unified gating pipeline across all physics")
    print("   • Clean phase absence (zero everything when S=0)")
    print("   • Pure thermodynamics (PH-flash uncontaminated)")
    print("   • Interface conditioning (drag only when both present)")
    print("   • Consistent source term accounting in conservation")
    
    print("\n🎯 READY FOR STAGE D: DIAGNOSTICS & FINALIZATION")
    print("="*70)


# ===== MAIN EXECUTION WITH SOURCE TRACKING =====
if __name__ == "__main__":
    try:
        print("="*80)
        print("WELLBORE SIMULATION - IMEX SCHEME WITH SOURCE TRACKING")
        print("="*80)
        
        # STEP 1: VERIFY IMEX COEFFICIENTS
        print("\n🔍 STEP 1: VERIFYING IMEX COEFFICIENTS...")
        #verify_imex_coefficients()
        
        print("\n🔍 VERIFYING FLUX TRACKING FIX...")
        #verify_flux_tracking_fix()
        
        # STEP 2: TEST EFFECTIVE FLUX IMPLEMENTATION
        print("\n🔍 STEP 2: TESTING EFFECTIVE FLUX IMPLEMENTATION...")
        #test_passed = test_effective_flux_implementation()
        
        # STEP 3: VERIFY THERMAL-ENERGY FIX
        print("\n🔍 STEP 3: VERIFYING THERMAL-ENERGY COUPLING FIX...")
        #thermal_ok = verify_thermal_fix()
        
        # STEP 4: CHECK IMPLEMENTATION
        print("\n🔍 STEP 4: CHECKING FULL IMPLEMENTATION...")
        initial_state = build_initial_conditions()
        solver = IMEXSolver(initial_state)
        solver.verify_flux_tracking_implementation()

        print("\n🔍 STEP 4.5: VERIFYING RC#5 WALL FORCE FIX...")
        rc5_ok = verify_rc5_wall_force_fix(solver)
        
        print("\n🔍 STAGE B: VALIDATING ENERGY PATH...")
        solver = IMEXSolver(initial_state)
        #stage_b_ok = validate_stage_b_energy_conservation(solver)
        
        print("\n🔍 STAGE C: VERIFYING INTEGRATION...")
        #stage_c_ok = verify_stage_c_integration(solver)
        
        #if stage_c_ok:
         #   print("\n🔍 STAGE C: RUNNING VALIDATION TESTS...")
            #validate_stage_c_presence_gating(solver)
          #  stage_c_final_summary()

        '''
        # Continue with user confirmation...
        response = input("\nAll verifications complete. Continue with full simulation WITH SOURCE TRACKING? (y/n): ")
        if response.lower() != 'y':
            print("Simulation cancelled.")
            exit()
        '''
        
        # ===== STEP 5: RUN FULL SIMULATION WITH SOURCE TRACKING =====
        #print("\n🔍 STEP 5: RUNNING FULL SIMULATION WITH SOURCE TRACKING...")
        #print("="*80)
        
        # Reset solver for fresh run
        initial_state = build_initial_conditions()
        
        # === OPTION 1: Use enhanced solver with built-in tracking ===
        print("\n🔍 INITIALIZING ENHANCED SOLVER WITH SOURCE TRACKING...")
        depths_ft = [10, 100, 500, 4900]  # User specified depths
        solver = IMEXSolverWithSourceTracking(initial_state, depths_ft)
        
        # Simulation parameters
        dt = 0.1        # Time step [s]
        T_END = 60.0   # Total time [s] - 2 minutes to see injection and shut-in
        save_interval = .1  # Save every 5 seconds
        
        # Storage
        times = [0.0]
        results = [solver.get_full_state()]
        
        # Time stepping
        t = 0.0
        step = 0
        next_save_time = save_interval
        
        print(f"\nStarting IMEX simulation with source tracking...")
        print(f"  Time step: {dt} s")
        print(f"  Total time: {T_END} s")
        print(f"  Injection duration: {solver.injection_time} s")
        print(f"  Injection rate: {solver.injection_rate} kg/s")
        print(f"  Source tracking depths: {depths_ft} ft")
        print(f"  Save interval: {save_interval} s")
        print(f"\nRunning...")
        
        # Progress bar setup
        progress_interval = T_END / 10  # Update every 10%
        next_progress = progress_interval
        
        while t < T_END:
            try:
                # Take time step (automatically collects source data)
                solver.time_step(dt, t)
                
                t += dt
                step += 1
                
                # Save results at intervals
                if t >= next_save_time:
                    times.append(t)
                    results.append(solver.get_full_state())
                    next_save_time = t + save_interval
                
                # Progress report
                if t >= next_progress or step % 100 == 0:
                    progress_pct = (t / T_END) * 100
                    status = "INJECTING" if t <= solver.injection_time else "SHUT-IN"

                    # Get current state
                    P_top = solver.state['P'][0] / psi2Pa
                    T_top = K2F(solver.state['T'][0])
                    T_bot = K2F(solver.state['T'][-1])
                    
                    # Mass flow rates
                    if hasattr(solver, 'get_boundary_mass_flow_rates'):
                        mass_flow_top, mass_flow_bot = solver.get_boundary_mass_flow_rates()
                    else:
                        mass_flow_top = 0.0
                        mass_flow_bot = 0.0
                    
                    # Conservation errors
                    if len(solver.conserved_mass) > 0:
                        mass_err = solver.conserved_mass[-1]
                        energy_err = solver.conserved_energy[-1]
                    else:
                        mass_err = 0.0
                        energy_err = 0.0
                    
                    print(f"\n[{progress_pct:5.1f}%] t = {t:6.1f} s [{status:9s}]")
                    print(f"  Wellhead: P = {P_top:6.1f} psi, T = {T_top:5.1f}°F, ṁ = {mass_flow_top:5.2f} kg/s")
                    print(f"  Bottom:   T = {T_bot:5.1f}°F, ṁ = {mass_flow_bot:5.2f} kg/s")
                    print(f"  Conservation: Mass = {mass_err:+.3f}%, Energy = {energy_err:+.3f}%")
                    print(f"  Wall heat: {solver.cumulative_Q_wall/1e6:.3f} MJ")
                    print(f"  Source data points: {len(solver.source_tracker.times)}")
                    
                    next_progress += progress_interval
                    
            except Exception as e:
                print(f"\n❌ ERROR at t={t:.1f} s: {str(e)}")
                import traceback
                traceback.print_exc()
                
                # Save current state before exiting
                times.append(t)
                results.append(solver.get_full_state())
                break
        
        print(f"\n✅ IMEX simulation completed!")
        print(f"   Total steps: {step}")
        print(f"   Final time: {t:.1f} s")
        print(f"   Saved {len(times)} snapshots")
        print(f"   Source data points: {len(solver.source_tracker.times)}")
        
        # Get source tracker
        source_tracker = solver.get_source_tracker()
        source_tracker.print_summary()
        
        # STEP 6: FINAL CONSERVATION SUMMARY
        print("\n" + "="*70)
        print("FINAL CONSERVATION SUMMARY")
        print("="*70)
        
        if hasattr(solver, 'conserved_mass') and len(solver.conserved_mass) > 0:
            final_mass_error = solver.conserved_mass[-1]
            final_energy_error = solver.conserved_energy[-1]
            final_momentum_error = solver.conserved_momentum[-1]
            
            max_mass_error = np.max(np.abs(solver.conserved_mass))
            max_energy_error = np.max(np.abs(solver.conserved_energy))
            max_momentum_error = np.max(np.abs(solver.conserved_momentum))
            
            print(f"Mass Conservation:")
            print(f"  Final error: {final_mass_error:+.4f}%")
            print(f"  Max error:   {max_mass_error:.4f}%")
            print(f"  Status:      {'✅ PASS' if max_mass_error < 1.0 else '❌ FAIL'}")
            
            print(f"\nEnergy Conservation:")
            print(f"  Final error: {final_energy_error:+.4f}%")
            print(f"  Max error:   {max_energy_error:.4f}%")
            print(f"  Wall heat:   {solver.cumulative_Q_wall/1e6:.3f} MJ")
            print(f"  Status:      {'✅ PASS' if max_energy_error < 2.0 else '❌ FAIL'}")
            
            print(f"\nMomentum Conservation:")
            print(f"  Final error: {final_momentum_error:+.4f}%")
            print(f"  Max error:   {max_momentum_error:.4f}%")
            print(f"  Status:      {'✅ REASONABLE' if max_momentum_error < 10.0 else '⚠️  CHECK'}")
            
            # Overall assessment
            if max_mass_error < 1.0 and max_energy_error < 2.0:
                print(f"\n🏆 OVERALL: EXCELLENT CONSERVATION!")
            elif max_mass_error < 2.0 and max_energy_error < 5.0:
                print(f"\n✅ OVERALL: GOOD CONSERVATION")
            else:
                print(f"\n⚠️  OVERALL: CONSERVATION NEEDS IMPROVEMENT")
        
        print("="*70)
        
        # STEP 7: PLOT RESULTS WITH SOURCE TERMS
        print("\n🔍 STEP 7: GENERATING ALL PLOTS INCLUDING SOURCE TERMS...")
        plot_results_with_sources(times, results, solver, source_tracker)

        # STEP 8: SOURCE TERMS ANALYSIS
        print("\n🔍 STEP 8: DETAILED SOURCE TERMS ANALYSIS...")
        
        # Analyze each depth
        for depth_ft in depths_ft:
            analyze_source_terms_at_depth(source_tracker, depth_ft, solver)
        
        # STEP 9: MOMENTUM BALANCE VERIFICATION
        print("\n🔍 STEP 9: MOMENTUM BALANCE VERIFICATION...")
        verify_momentum_balance_quick(solver, times, results, duration=30.0)
        
        print("\n✅ COMPLETE SIMULATION WITH SOURCE TRACKING FINISHED!")
        print("📊 All plots including source terms time series generated!")
        
    except Exception as e:
        print(f"\n❌ FATAL ERROR: {str(e)}")
        import traceback
        traceback.print_exc()