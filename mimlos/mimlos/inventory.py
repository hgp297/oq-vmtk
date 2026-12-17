from pathlib import Path
import pandas as pd
import numpy as np
from . import nbcc
from openquake.vmtk.units import units
from . import ductility
from . import nmfs
from . import ml

DESIGN_HAZARD_PATH = Path(__file__).resolve().parent / "data" / "hazard" / "design"
CAPACITY_DATA_PATH = Path(__file__).resolve().parent / "data" / "capacity" 

class Inventory:
    """
    Manage the inventory database for a portfolio.

    This class contains the main data, including inputs with survey
    information, translations to modelling parameters.

    Methods hosted include preprocessing functions and step-by-step
    functions to go through the assessment methodology.

    Field names are currently hard-coded to be of the formatting
    used by the City of Vancouver's Real Estate and Facilities Management
    (CoV REFM) building survey sheet.
    
    Attributes
    ----------
    df : dataframe
        Original raw dataframe read in from a path.
        TODO: specify rules/data validation/assertion

    Methods
    -------

    load_from_csv(cls, path: str | Path) -> "Inventory"
        Load the csv from a path
    """

    # load 2020 hazard design values for the class
    VANCOUVER_CITY_HALL_DESIGN_HAZARD_2020 = pd.read_csv(
        DESIGN_HAZARD_PATH / '2020_BC_Vancouver_cityhall_Hoteldeville.csv',
        encoding="cp863")
    VANCOUVER_CITY_HALL_DESIGN_HAZARD_2020.rename(
        columns={VANCOUVER_CITY_HALL_DESIGN_HAZARD_2020.columns[0]: "site_designation"}, inplace=True)
    VANCOUVER_CITY_HALL_DESIGN_HAZARD_2020.set_index('site_designation', inplace=True)

    VANCOUVER_GRANVILLE41_DESIGN_HAZARD_2020 = pd.read_csv(
        DESIGN_HAZARD_PATH / '2020_BC_Vancouver_Granville&41Ave_rueGranvilleet41eav.csv',
        encoding="cp863")
    VANCOUVER_GRANVILLE41_DESIGN_HAZARD_2020.rename(
            columns={VANCOUVER_GRANVILLE41_DESIGN_HAZARD_2020.columns[0]: "site_designation"}, inplace=True)
    VANCOUVER_GRANVILLE41_DESIGN_HAZARD_2020.set_index('site_designation', inplace=True)

    
    # load 2025 hazard design values for the class
    VANCOUVER_CITY_HALL_DESIGN_HAZARD_2025 = pd.read_csv(
        DESIGN_HAZARD_PATH / '2025_BC_Vancouver_cityhall_Hoteldeville.csv',
        encoding="cp863")
    VANCOUVER_CITY_HALL_DESIGN_HAZARD_2025.rename(
        columns={VANCOUVER_CITY_HALL_DESIGN_HAZARD_2025.columns[0]: "site_designation"}, inplace=True)
    VANCOUVER_CITY_HALL_DESIGN_HAZARD_2025.set_index('site_designation', inplace=True)

    VANCOUVER_GRANVILLE41_DESIGN_HAZARD_2025 = pd.read_csv(
        DESIGN_HAZARD_PATH / '2025_BC_Vancouver_Granville&41Ave_rueGranvilleet41eav.csv',
        encoding="cp863")
    VANCOUVER_GRANVILLE41_DESIGN_HAZARD_2025.rename(
            columns={VANCOUVER_GRANVILLE41_DESIGN_HAZARD_2025.columns[0]: "site_designation"}, inplace=True)
    VANCOUVER_GRANVILLE41_DESIGN_HAZARD_2025.set_index('site_designation', inplace=True)

    def __init__(self, df: pd.DataFrame):
        self.df_raw = df
        self.inventory_df = self.filter_reviewed()

        

    @classmethod
    def load_from_csv(cls, path: str | Path) -> "Inventory":
        """
        Loads in the raw survey csv and stores it within the class

        Parameters
        ----------
        cls : Inventory class

        path : Path
            Pathlib style path to the csv, which should be exported from
            an refm-style sheet. Currently, it expects for the header row 
            to be the second row of the sheet (index 1).

        Returns
        -------
        Inventory.df : stores the raw survey as a DataFrame
        """
        path = Path(path)

        # hardcoded to have header as row 2 (index 1)
        # assert that the header row is not empty
        header = pd.read_csv(
            path,
            encoding="cp863",
            header=None,
            skiprows=1,
            nrows=1,
        ).iloc[0]

        assert header.notna().all(), "Header row contains empty fields"

        df = pd.read_csv(path, encoding='cp863', header=1)
        return cls(df)
    
    @classmethod
    def load_from_df(cls, df: pd.DataFrame) -> "Inventory":
        """
        Loads directly from a DataFrame

        Parameters
        ----------
        cls : Inventory class

        df : pd.DataFrame
            DataFrame compatible with the REFM format.

        Returns
        -------
        Inventory.df : stores the raw survey as a DataFrame
        """
        
        return cls(df)


### transformations (preprocessing)

    def filter_reviewed(self):
        '''
        Filter the data to only engineer-reviewed buildings to ensure
        that the df row are more completely surveyed.

        Parameters
        ----------
        self: Instance of Inventory. Should have df_raw attribute
        generated from csv.

        Returns
        -------
        pd.DataFrame with only non-empty "Approved?" rows.
        '''
        return self.df_raw[self.df_raw['Approved?'].notna()].copy()

    def latest_seismic_upgrade_year(self):
        '''
        Cleans the seismic upgrade year field to only
        the latest year found.

        Cleans the "NBC Code Year (Original Building)" field to 
        the original NBCC year. Fill to construction year if pre-code.
        '''
        years = (
            self.inventory_df["Description of Seismic Upgrade and Year if Applicable"]
            .astype("string")
            .str.extractall(r"(\d{4})")[0]
            .astype("Int64")
            .groupby(level=0)
            .max()
        )

        # read Seismic Upgrading Case
        # if the case awards SQST score of 0.6 or more, consider it an effective seismic upgrade
        self.inventory_df["latest_seismic_upgrade_year"] = (
            years.reindex(self.inventory_df.index)
        )

        lfrs = self.inventory_df["LFRS"]
        case = self.inventory_df["Seismic Upgrading Case"]

        case_3_satisfies_sfrs = lfrs.apply(
            lambda x: any(system in {"WLF-P9", "WLF", "WPB", "SMF", "SBF", "SLF", 
                                     "SCW", "CSW", "PCW", "PCF1", "PCF2", "RML", "RMC"} for system in x)
        )

        is_case_1_2 = case.isin(["Case 1", "Case 2"])
        is_case_1_2_3 = case.isin(["Case 1", "Case 2", "Case 3"])

        self.inventory_df["effective_seismic_upgrade_yn"] = np.where(
            (case_3_satisfies_sfrs & is_case_1_2_3) |
            (~case_3_satisfies_sfrs & is_case_1_2),
            "Yes",
            "No",
        )


        # self.inventory_df["effective_seismic_upgrade_yn"] = self.inventory_df["Comprehensive Seismic Upgrade (Y/N)"].fillna("No")

        self.inventory_df["original_nbcc_year"] = (
            pd.to_numeric(
                self.inventory_df["NBC Code Year (Original Building)"]
                .astype("string")
                .str.extract(r"(\d+\.?\d*)")[0],
                errors="coerce",
            )
            .fillna(
                pd.to_numeric(
                    self.inventory_df["Year Built"],
                    errors="coerce",
                )
            )
            .astype("Int64")
        )

### calculation functions

    def preprocess_inventory(self):
        '''
        Various cleaning of "reviewed" data


        '''
        self.inventory_df['LFRS'] = list(zip(self.inventory_df['Seismic Force Resisting System in the North-South Direction'], 
                                             self.inventory_df['Seismic Force Resisting System in the East-West Direction']))
        
        # if no building height, h_j is 3.5 meters per floor
        # if building height, divide it by n_stories
        height = self.inventory_df[
            "Building Height (Total Height Above Ground (m) to Roof Slab)"
        ]
        floors = self.inventory_df["Floors Above Grade"].astype(int)
        self.inventory_df["n_stories"] = self.inventory_df["Floors Above Grade"].astype(int).values

        self.inventory_df["h_j"] = [
            np.full(
                n,
                3.5 if pd.isna(h) else h / n,
            ) * units.m
            for h, n in zip(height, floors)
        ]

        self.inventory_df["H_n"] = self.inventory_df["h_j"].map(sum)

        # clean upgrade year column
        self.latest_seismic_upgrade_year()

        # determine latest year of seismic code
        self.inventory_df['effective_nbcc_year'] = nbcc.determine_effective_nbcc_year(
            self.inventory_df["original_nbcc_year"],
            self.inventory_df["latest_seismic_upgrade_year"],
            self.inventory_df["effective_seismic_upgrade_yn"]
        )

        # determine code level for each lfrs per direction
        self.determine_code_level()


    def estimate_Vs(self):
        '''
        Estimate the lateral strength of the building by using the 
        static lateral base shear estimate of the code at the time 
        of the construction or latest upgrade of the building.


        '''

        # self.inventory_df['n_stories'] = self.inventory_df['n_stories'].astype(int)

        # determine fundamental periods
        self.inventory_df['T_n'] = self.inventory_df.apply(
            nbcc.determine_period, axis=1
        ) 
        
        self.inventory_df['T_eff'] = [
            (
                nbcc.determine_effective_period(lfrs[0], T_n[0][0], h_n, A_bldg, calibrate_to_yield=False),
                nbcc.determine_effective_period(lfrs[1], T_n[1][0], h_n, A_bldg, calibrate_to_yield=False),
            )
            for lfrs, T_n, h_n, A_bldg in zip(
                self.inventory_df["LFRS"],
                self.inventory_df["T_n"],
                self.inventory_df["H_n"],
                self.inventory_df["Ground Floor Plan Area (sq.m.)"],
            )
        ]
        
        self.inventory_df['T_secant'] = [
            (
                nbcc.determine_effective_period(lfrs[0], T_n[0][0], h_n, A_bldg, calibrate_to_yield=True),
                nbcc.determine_effective_period(lfrs[1], T_n[1][0], h_n, A_bldg, calibrate_to_yield=True),
            )
            for lfrs, T_n, h_n, A_bldg in zip(
                self.inventory_df["LFRS"],
                self.inventory_df["T_n"],
                self.inventory_df["H_n"],
                self.inventory_df["Ground Floor Plan Area (sq.m.)"],
            )
        ]

        # calculate the original base shear
        def calc_design_base_shear_capacity(row):
            # determine hazard based on year, site class, and location
            # store as dict to pass to code-calculation function
            seismic_hazard_dict = self.determine_seismic_hazard_params(
                year=int(row['effective_nbcc_year']),
                site_class=row["Site Class"],
                location='vancouver_city_hall'
            )

            # calculate code strength 
            return nbcc.determine_code_strength(row, seismic_hazard_params=seismic_hazard_dict)

        # apply to every row
        self.inventory_df['original_nbcc_unfactored_Vd'] = self.inventory_df.apply(
            calc_design_base_shear_capacity, axis=1
        )

        # factor load using best guess at working stress/ultimate stress/limit state design
        # at the time

        # we assume that SEG adjustments will account for overstrength
        self.inventory_df['SEG_adjusted_NBCC_factored_Ve'] = self.inventory_df.apply(
            nbcc.adjust_base_shear_capacity_SEG, axis=1
        )

        def calc_SEG_base_shear_demand(row):
            # uses the 2025 NBCC seismic base shear demand for evaluation
            # VQE = kappa * alpha_q * V_N
            # determine hazard based on year, site class, and location
            # store as dict to pass to code-calculation function

            seismic_hazard_dict = self.determine_seismic_hazard_params(
                year=2025,
                site_class=row["Site Class"],
                location='vancouver_city_hall'
            )

            # calculate code strength V_N
            return nbcc.vs_nbcc_2025(row, seismic_hazard_params=seismic_hazard_dict, historical_mode=True)

        # considering ductility deficiencies of previous code versions
        # what is the required Vd according to 2025 NBCC to be okay
        self.inventory_df['NBCC_2025_unfactored_Vd'] = self.inventory_df.apply(
                calc_SEG_base_shear_demand, axis=1
            )

        # distribute the factored forces across stories using 2025 code methodology
        self.inventory_df['Vd_distributed_SEG_adjusted_NBCC_factored_Ve'] = self.inventory_df.apply(
            nbcc.distribute_story_shear, axis=1
        )
        
        self.inventory_df['Vdj_story_design_shear'] = self.inventory_df['Vd_distributed_SEG_adjusted_NBCC_factored_Ve'].copy()
        # self.inventory_df['Vyj_story_yield_shear'] = [tuple(x * y for x, y in zip(t1, t2)) 
        #                             for t1, t2 in zip(
        #                                 self.inventory_df['Vdj_story_design_shear'], 
        #                                 self.inventory_df['hazus_Omega_y_yield_overstrength'])]
        self.inventory_df['Vyj_story_yield_shear'] = [tuple(x * y for x, y in zip(t1, t2)) 
                                    for t1, t2 in zip(
                                        self.inventory_df['Vdj_story_design_shear'], 
                                        self.inventory_df['Ro_SEG'])]
        self.inventory_df['Vpj_story_peak_shear'] = [tuple(x * y for x, y in zip(t1, t2)) 
                                    for t1, t2 in zip(
                                        self.inventory_df['Vyj_story_yield_shear'], 
                                        self.inventory_df['SEG_peak_to_yield_overstrength'])]

    
        self.inventory_df['Vdj_story_design_shear_kN'] = [ (V_j[0]*np.sum(W_j), V_j[1]*np.sum(W_j))
            for V_j, W_j, in zip(
                self.inventory_df["Vdj_story_design_shear"],
                self.inventory_df["W_nbcc_x_kN"],
            )]
        self.inventory_df['Vyj_story_yield_shear_kN'] = [ (V_j[0]*np.sum(W_j), V_j[1]*np.sum(W_j))
            for V_j, W_j, in zip(
                self.inventory_df["Vyj_story_yield_shear"],
                self.inventory_df["W_nbcc_x_kN"],
            )]
        self.inventory_df['Vpj_story_peak_shear_kN'] = [ (V_j[0]*np.sum(W_j), V_j[1]*np.sum(W_j))
            for V_j, W_j, in zip(
                self.inventory_df["Vpj_story_peak_shear"],
                self.inventory_df["W_nbcc_x_kN"],
            )]

    def calibrate_yield_period(self):

        # here, hijack the procedure

        # prepare the existing inventory 
        fit_input_df = self.inventory_df.copy()
        assert 'Vyj_story_yield_shear' in fit_input_df, "Yield shear has not been calculated yet."
        fit_input_df['Vy/W'] = [ (V_j[0][0], V_j[1][0])
            for V_j in fit_input_df["Vyj_story_yield_shear"]]

        fit_input_df = fit_input_df.rename(columns={
            'LFRS': 'system',
            'code_level_single': 'code_level',
            'Vy/W': 'normalized_strength',
        })

        fit_result_df = self.predict_yield_drift_hybrid(fit_input_df)
        self.inventory_df = pd.concat([
            self.inventory_df, fit_result_df
        ], axis=1)

    def predict_yield_drift_hybrid(self, df):
        # fit one-time ubc database
        ubc_db = pd.read_csv(
            CAPACITY_DATA_PATH / 'arup_ubc_archetypes.csv')
        ubc_db['code_level'] = ubc_db['code_level'].map({
            'Pre-code': 'pre-code',
            'First-code': 'low-code',
            'Moderate-code': 'moderate-code',
            'Benchmark-code': 'high-code'
        })
        # combine with srg database
        srg_db = pd.read_csv(
            CAPACITY_DATA_PATH / 'srg3_archetypes.csv')

        yield_db = pd.concat([ubc_db, srg_db], axis=0)
        self.yield_mdl = ml.YieldDriftModel().fit(yield_db)


        df_ns = pd.DataFrame({
            "system": df["system"].str[0],
            "code_level": df["code_level"].str[0],
            "n_stories": df["n_stories"],
            "normalized_strength": df["normalized_strength"].str[0],
        }, index=df.index)

        df_ew = pd.DataFrame({
            "system": df["system"].str[1],
            "code_level": df["code_level"].str[1],
            "n_stories": df["n_stories"],
            "normalized_strength": df["normalized_strength"].str[1],
        }, index=df.index)

        fit_result_ns = self.yield_mdl.predict(df_ns)
        fit_result_ew = self.yield_mdl.predict(df_ew)

        return pd.DataFrame({
            col: list(zip(fit_result_ns[col], fit_result_ew[col]))
            for col in fit_result_ns.columns
        }, index=df.index)


    def estimate_capacities(self):
        '''
        Estimate the strength and displacement capacities of the building
        using the code-level and typology of the building, along with
        the original design strength.

        These values are reference values (_y, _u, _p, _pc) that are fed into 
        custom capacity curve builders, which may further modify them to match
        a desired capacity curve.
        '''

        # calculate shear stiffness in each direction
        self.inventory_df["GA_building_shear_stiffness_kN"] = [
            (
                nmfs.calculate_shear_stiffness(T[0], h, W),
                nmfs.calculate_shear_stiffness(T[1], h, W),
            )
            for T, h, W in zip(
                self.inventory_df["T_n"],
                self.inventory_df["h_j"],
                self.inventory_df["weight_x_kN"],
            )
        ]

        # TODO: pass soft story flag, modify for cracking
        # calculate yield from the assumption that displacements
        # follows mode shape assuming regular building, and that
        # yield base shear represents
        self.inventory_df["modal_k0"] = [
            (
                nmfs.determine_sdof_stiffness(int(nst), T_eff[0], m_0),
                nmfs.determine_sdof_stiffness(int(nst), T_eff[1], m_0),
            )
            for nst, T_eff, m_0 in zip(
                self.inventory_df["n_stories"],
                # self.inventory_df["T_secant"],
                self.inventory_df["T_y_hybrid"],
                self.inventory_df["m0_redistributed"],
            )
        ]

        # yield drift ratio using k0 estimate
        # deltay * k0 = Vy
        self.inventory_df['delta_yj_yield_drift'] = [ (V_j[0]/k0[0], V_j[1]/k0[1])
            for V_j, k0 in zip(
                self.inventory_df["Vyj_story_yield_shear_kN"],
                self.inventory_df["modal_k0"]
            )]

        # self.inventory_df['delta_pj_peak_drift'] = [tuple(mu * omega * deltay for mu, omega, deltay in zip(mu_, omega_, deltay_)) 
        #     for mu_, omega_, deltay_ in zip(
        #         self.inventory_df['hazus_mu_ductility'], 
        #         self.inventory_df['hazus_Omega_p_peak_overstrength'],
        #         self.inventory_df['delta_yj_yield_drift'])]

        self.inventory_df['delta_pj_peak_drift'] = [tuple(rd * deltay for rd, deltay in zip(rd_, deltay_)) 
                    for rd_, deltay_ in zip(
                        self.inventory_df['SEG_ultimate_to_yield_ductility'], 
                        self.inventory_df['delta_yj_yield_drift'])]

        self.inventory_df['delta_uj_ultimate_drift'] = [tuple(rd * deltay for rd, deltay in zip(rd_, deltay_)) 
                    for rd_, deltay_ in zip(
                        self.inventory_df['SEG_ultimate_to_yield_ductility'], 
                        self.inventory_df['delta_yj_yield_drift'])]

        self.inventory_df['delta_pcj_postcap_drift'] = [tuple(rd * theta_y for rd, theta_y in zip(rd_, dy_)) 
            for rd_, dy_ in zip(
                self.inventory_df['SEG_postcap_to_yield_ductility'], 
                self.inventory_df['delta_yj_yield_drift'])]

        
        self.inventory_df["theta_yj_yield_drift_ratio"] = [tuple(uj / hj for uj in delta_tuples) 
            for delta_tuples, hj in zip(self.inventory_df['delta_yj_yield_drift'], self.inventory_df['h_j'])
        ]

        self.inventory_df["theta_uj_ultimate_drift_ratio"] = [tuple(uj / hj for uj in delta_tuples) 
            for delta_tuples, hj in zip(self.inventory_df['delta_uj_ultimate_drift'], self.inventory_df['h_j'])
        ]

        # calculate (k0) peak displacements for each direction
        self.inventory_df["theta_pj_peak_drift_ratio"] = [tuple(uj / hj for uj in delta_tuples) 
            for delta_tuples, hj in zip(self.inventory_df['delta_pj_peak_drift'], self.inventory_df['h_j'])
        ]

        self.inventory_df["theta_pcj_postcap_drift_ratio"] = [tuple(uj / hj for uj in delta_tuples) 
            for delta_tuples, hj in zip(self.inventory_df['delta_pcj_postcap_drift'], self.inventory_df['h_j'])
        ]


        # # calculate (NMFS) yield from GA for each direction
        # self.inventory_df['delta_yj_yield_drift"] = [
        #     (
        #         nmfs.calculate_elastic_displacement(V_j[0]*np.sum(W_j), h_j, GA[0]),
        #         nmfs.calculate_elastic_displacement(V_j[1]*np.sum(W_j), h_j, GA[1])
        #     )
        #     for V_j, W_j, h_j, GA in zip(
        #         self.inventory_df["Vyj_story_yield_shear"],
        #         self.inventory_df["W_nbcc_x_kN"],
        #         self.inventory_df["h_j"],
        #         self.inventory_df["GA_building_shear_stiffness_kN"],
        #     )
        # ]

        # # calculate (NMFS) peak displacements for each direction
        # self.inventory_df['delta_pj_peak_drift'] = [tuple(mu * omega * deltay for mu, omega, deltay in zip(mu_, omega_, deltay_)) 
        #                             for mu_, omega_, deltay_ in zip(
        #                                 self.inventory_df['hazus_mu_ductility'], 
        #                                 self.inventory_df['hazus_Omega_p_peak_overstrength'],
        #                                 self.inventory_df['delta_yj_yield_drift'])]

        # # corresponding drift ratios
        # self.inventory_df["theta_yj_yield_drift_ratio"] = [
        #     (
        #         delta_j[0] / h_j,
        #         delta_j[1] / h_j,
        #     )
        #     for delta_j, h_j in zip(
        #         self.inventory_df['delta_yj_yield_drift"],
        #         self.inventory_df["h_j"],
        #     )
        # ]       

        # # corresponding drift ratios
        # self.inventory_df["theta_pj_peak_drift_ratio"] = [
        #     (
        #         delta_j[0] / h_j,
        #         delta_j[1] / h_j,
        #     )
        #     for delta_j, h_j in zip(
        #         self.inventory_df['delta_pj_peak_drift"],
        #         self.inventory_df["h_j"],
        #     )
        # ]

        results = [
            nmfs.build_capacity_curves(*row)
            for row in zip(
                self.inventory_df["LFRS"],
                self.inventory_df["Vyj_story_yield_shear"],
                self.inventory_df["Vpj_story_peak_shear"],
                self.inventory_df["SEG_residual_strength_ratio"],
                self.inventory_df["theta_yj_yield_drift_ratio"],
                self.inventory_df["theta_pj_peak_drift_ratio"],
                self.inventory_df["theta_uj_ultimate_drift_ratio"],
                self.inventory_df["theta_pcj_postcap_drift_ratio"],
            )
        ]

        for col in ["story_normalized_shear", "story_drift_ratio_capacity"]:
            self.inventory_df[col] = [r[col] for r in results]

        self.inventory_df["roof_drift_ratio_capacity"] = [
            (
                np.mean(arr1, axis=0),
                np.mean(arr2, axis=0),
            )
            for arr1, arr2 in self.inventory_df["story_drift_ratio_capacity"]
        ]

        self.inventory_df["story_forces_kN"] = [tuple(V_div_W * np.sum(W_x) for V_div_W in V_tuples) 
            for V_tuples, W_x in zip(self.inventory_df['story_normalized_shear'], self.inventory_df['W_nbcc_x_kN'])
        ]

        self.inventory_df["story_drift_capacity_m"] = [
            tuple(np.asarray(d) * np.asarray(hj)[:, None] for d in d_tuple)   # (n_st, n_pts) * (n_st, 1)
            for d_tuple, hj in zip(
                self.inventory_df["story_drift_ratio_capacity"],
                self.inventory_df["h_j"],
            )
        ]

        self.inventory_df["yield_drift_ratio"] = [
            (
                np.mean(u1),
                np.mean(u2),
            )
            for u1, u2 in self.inventory_df["theta_yj_yield_drift_ratio"]
        ]

        self.inventory_df["effective_yield_drift_ratio"] =  [ (
            Vpj[0]/Vyj[0]*deltayj[0], 
            Vpj[1]/Vyj[1]*deltayj[1], 
            )
            for Vpj, Vyj, deltayj in zip(
                self.inventory_df["Vpj_story_peak_shear"],
                self.inventory_df["Vyj_story_yield_shear"],
                self.inventory_df["yield_drift_ratio"],
            )]

        self.inventory_df["ultimate_drift_ratio"] = [
            (
                np.mean(u1),
                np.mean(u2),
            )
            for u1, u2 in self.inventory_df["theta_uj_ultimate_drift_ratio"]
        ]

        self.inventory_df["postcap_residual_drift_ratio"] = [
            (
                np.mean(u1),
                np.mean(u2),
            )
            for u1, u2 in self.inventory_df["theta_pcj_postcap_drift_ratio"]
        ]

    def estimate_loads(self):
        '''
        Estimate weight of the building based on SEG's weight of content
        based on Occupancy Type and SFRS. Dead load estimation for floor and roof systems
        are based on CISC Table on 7-69. 

        Weight here are meant to be estimations of actual weight of the content, not
        design loads or factored loads.
        '''

        self.inventory_df['weight_x_kN'] = self.inventory_df.apply(
            nbcc.determine_content_weight, axis=1
        )

        self.inventory_df['mass_x_tonne'] = self.inventory_df['weight_x_kN'] / units.g
        
        self.inventory_df['total_mass_tonne'] = [sum(x) for x in self.inventory_df['mass_x_tonne']]

        # m0 is mass redistributed s.t. total mass stays the same
        # but roof has 75% of floor mass
        self.inventory_df['m0_redistributed'] = np.where(self.inventory_df['n_stories'] > 1,
                                                         self.inventory_df['total_mass_tonne'] /(self.inventory_df['n_stories'] - 1 + 0.75),
                                                         self.inventory_df['total_mass_tonne'])
        
        self.inventory_df['W_nbcc_x_kN'] = self.inventory_df.apply(
            nbcc.determine_seismic_W_nbcc, axis=1
        )

        self.inventory_df['vertical_load_x_kPa'] = (self.inventory_df['weight_x_kN']/
                                                self.inventory_df["Ground Floor Plan Area (sq.m.)"]*units.m2)



    def determine_code_level(self):
        '''
        From the construction year and the archetype of the building,
        determine the level of code construction for the building.
        
        This is used to redispatch to ductility values as outlined by
        HAZUS.
        
        Definitions for pre-, low-, and moderate code match that 
        of the 2025 UBC Seismic Risk study performed by Arup. Definitions
        of benchmark high-code are set by the Seismic Evaluation Guidelines
        
        Parameters
        -------------
        row['effective_nbcc_year']: int
                year of code design
            
        row["Seismic Force Resisting System in the North-South Direction"]: str
            modern-classification of the n-s lateral force resisting system in the 
            NRC Seismic Evaluation Guidelines typologies

        row["Seismic Force Resisting System in the East-West Direction"]: str
            modern-classification of the e-w lateral force resisting system in the 
            NRC Seismic Evaluation Guidelines typologies

        Returns
        -------------
        '''
        code_year = self.inventory_df["effective_nbcc_year"]
        lfrs_ns = self.inventory_df["Seismic Force Resisting System in the North-South Direction"]
        lfrs_ew = self.inventory_df["Seismic Force Resisting System in the East-West Direction"]

        def code_lookup(lfrs_series):
            ylc, ymc, yhc = nbcc.get_code_bins(lfrs_series)
                
            code_level = np.select(
                [
                    code_year < ylc,
                    code_year < ymc,
                    code_year < yhc,
                    ],
                [
                    "pre-code",
                    "low-code",
                    "moderate-code",
                ],
                default="high-code",
            )
            return [str(x) for x in code_level]
        
        code_level_ns = code_lookup(lfrs_ns)
        code_level_ew = code_lookup(lfrs_ew)
        self.inventory_df['code_level'] = list(zip(code_level_ns, code_level_ew))
        ductility_ns = [
            ductility.DUCTILITY_LOOKUP_TABLE.loc[code_ns, lfrs_ns]
            for (lfrs_ns, _), (code_ns, _) in zip(
                self.inventory_df["LFRS"],
                self.inventory_df["code_level"],
            )
        ]

        ductility_ew = [
            ductility.DUCTILITY_LOOKUP_TABLE.loc[code_ew, lfrs_ew]
            for (_, lfrs_ew), (_, code_ew) in zip(
                self.inventory_df["LFRS"],
                self.inventory_df["code_level"],
            )
        ]

        self.inventory_df["ductility_level"] = list(zip(ductility_ns, ductility_ew))

        
    # TODO: rename this and update documentation (no longer Hazus)
    def determine_ductility_parameters(self):
        '''
        Returns HAZUS parameters

        C_s, design strength as fraction of building weight

        overstrength_ratios
        gamma: yield, ratio of yield to design strength
        lambda: ultimate, ratio of ultimate to yield strength

        ductility factor mu
        ratio of ultimate displacement to lambda * yield displacement
        '''

        lfrs_ns = self.inventory_df["Seismic Force Resisting System in the North-South Direction"]
        lfrs_ew = self.inventory_df["Seismic Force Resisting System in the East-West Direction"]

        # determine FEMA/Hazus typology
        fema_ns_stem = lfrs_ns.map(ductility.SEG_TO_FEMA_TYPOLOGY)
        fema_ew_stem = lfrs_ew.map(ductility.SEG_TO_FEMA_TYPOLOGY)

        height_conditions = [
            (self.inventory_df['n_stories'] < 4),
            (self.inventory_df['n_stories'] < 7) & (self.inventory_df['n_stories'] >= 4),
            (self.inventory_df['n_stories'] > 7),
        ]

        height_archetypes = ['L', 'M', 'H']
        no_height_delin = ["W1", "W2", "S3", "PC1"]

        height_suffix = np.select(height_conditions, height_archetypes, default="")
        self.inventory_df["FEMA_lfrs_ns"] = np.where(
            fema_ns_stem.isin(no_height_delin),
            fema_ns_stem,
            fema_ns_stem + height_suffix,
        )

        self.inventory_df["FEMA_lfrs_ew"] = np.where(
            fema_ew_stem.isin(no_height_delin),
            fema_ew_stem,
            fema_ew_stem + height_suffix,
        )

        # map hazus parameters
        self.inventory_df["hazus_Cs_design_strength"] = [
            (
                ductility.HAZUS_DESIGN_STRENGTH_TABLE.loc[code[0], lfrs_ns],
                ductility.HAZUS_DESIGN_STRENGTH_TABLE.loc[code[1], lfrs_ew],
            )
            for code, lfrs_ns, lfrs_ew
            in zip(self.inventory_df["code_level"], 
                   self.inventory_df["FEMA_lfrs_ns"], 
                   self.inventory_df["FEMA_lfrs_ew"])
        ]

        self.inventory_df["hazus_Omega_y_yield_overstrength"] = [
            (
                ductility.HAZUS_PUSHOVER_TABLE.loc["gamma", lfrs_ns],
                ductility.HAZUS_PUSHOVER_TABLE.loc["gamma", lfrs_ew],
            )
            for lfrs_ns, lfrs_ew
            in zip(self.inventory_df["FEMA_lfrs_ns"], 
                   self.inventory_df["FEMA_lfrs_ew"])
        ]


        self.inventory_df["hazus_Omega_p_peak_overstrength"] = [
            (
                ductility.HAZUS_PUSHOVER_TABLE.loc["lambda", lfrs_ns],
                ductility.HAZUS_PUSHOVER_TABLE.loc["lambda", lfrs_ew],
            )
            for lfrs_ns, lfrs_ew
            in zip(self.inventory_df["FEMA_lfrs_ns"], 
                    self.inventory_df["FEMA_lfrs_ew"])
        ]

        self.inventory_df["hazus_mu_ductility"] = [
            (
                ductility.HAZUS_DUCTILITY_TABLE.loc[code[0], lfrs_ns],
                ductility.HAZUS_DUCTILITY_TABLE.loc[code[1], lfrs_ew],
            )
            for code, lfrs_ns, lfrs_ew
            in zip(self.inventory_df["code_level"], 
                   self.inventory_df["FEMA_lfrs_ns"], 
                   self.inventory_df["FEMA_lfrs_ew"])
        ]

        

        self.inventory_df["hazus_mu_times_Omega_p"] = [
            (
                ductility.HAZUS_DUCTILITY_TABLE.loc[code[0], lfrs_ns]*ductility.HAZUS_PUSHOVER_TABLE.loc["lambda", lfrs_ns],
                ductility.HAZUS_DUCTILITY_TABLE.loc[code[1], lfrs_ew]*ductility.HAZUS_PUSHOVER_TABLE.loc["lambda", lfrs_ew],
            )
            for code, lfrs_ns, lfrs_ew
            in zip(self.inventory_df["code_level"], 
                   self.inventory_df["FEMA_lfrs_ns"], 
                   self.inventory_df["FEMA_lfrs_ew"])
        ]

        ##### SEG adjustments
        self.inventory_df["SEG_load_factor_adjustment"] = [
            (
                nbcc.adjusted_earthquake_load_factor(lfrs=sfrs[0], code_year=yr),
                nbcc.adjusted_earthquake_load_factor(lfrs=sfrs[1], code_year=yr),
            )
            for yr, sfrs,
            in zip(self.inventory_df["effective_nbcc_year"], 
                    self.inventory_df["LFRS"])
        ]

        # map historical Rd Ro from SEG

        self.inventory_df["Rd_2025"] = [
            (
                nbcc.R_D_TABLE(sfrs[0], ductility_level=nbcc.DUCTILITY_LOOKUP_TABLE.loc["high-code", sfrs[0]]),
                nbcc.R_D_TABLE(sfrs[1], ductility_level=nbcc.DUCTILITY_LOOKUP_TABLE.loc["high-code", sfrs[1]]),
            )
            for lvl, sfrs
            in zip(
                self.inventory_df["code_level"], 
                self.inventory_df["LFRS"])
        ]

        
        self.inventory_df["Rd_SEG"] = [
            (
                nbcc.get_historical_Rd(code_year=yr, code_level=lvl[0], lfrs=sfrs[0], number_of_stories=ns),
                nbcc.get_historical_Rd(code_year=yr, code_level=lvl[1], lfrs=sfrs[1], number_of_stories=ns),
            )
            for yr, lvl, sfrs, ns
            in zip(self.inventory_df["effective_nbcc_year"], 
                    self.inventory_df["code_level"], 
                    self.inventory_df["LFRS"],
                    self.inventory_df["n_stories"])
        ]

        
        self.inventory_df["Ro_SEG"] = [
            (
                nbcc.get_historical_Ro(code_year=yr, code_level=lvl[0], lfrs=sfrs[0]),
                nbcc.get_historical_Ro(code_year=yr, code_level=lvl[1], lfrs=sfrs[1]),
            )
            for yr, lvl, sfrs
            in zip(self.inventory_df["effective_nbcc_year"], 
                    self.inventory_df["code_level"], 
                    self.inventory_df["LFRS"])
        ]

        self.inventory_df["SEG_total_yield_overstrength"] = [
            (
                lf[0]*ro[0],
                lf[1]*ro[1],
            )

            for lf, ro in zip(
                self.inventory_df['SEG_load_factor_adjustment'], 
                self.inventory_df['Ro_SEG'])]
        

        self.inventory_df["SEG_peak_to_yield_overstrength"] = [
            (
                ductility.estimate_SEG_peak_to_yield_overstrength(lfrs=sfrs[0], number_of_stories=nst, Ro=Ro_hist[0]),
                ductility.estimate_SEG_peak_to_yield_overstrength(lfrs=sfrs[1], number_of_stories=nst, Ro=Ro_hist[1]),
            )

            for sfrs, nst, Ro_hist in zip(
                self.inventory_df['LFRS'], 
                self.inventory_df['n_stories'],
                self.inventory_df['SEG_total_yield_overstrength']
                )]
        
        self.inventory_df["SEG_ultimate_to_yield_ductility"] = [
            (
                ductility.estimate_SEG_ductility(lfrs=sfrs[0], number_of_stories=nst, code_level=cdlvl[0], Rd_2025=Rd_cur[0], Rd_historical=Rd_hist[0]),
                ductility.estimate_SEG_ductility(lfrs=sfrs[1], number_of_stories=nst, code_level=cdlvl[1], Rd_2025=Rd_cur[1], Rd_historical=Rd_hist[1]),
            )

            for sfrs, nst, cdlvl, Rd_cur, Rd_hist in zip(
                self.inventory_df['LFRS'], 
                self.inventory_df['n_stories'],
                self.inventory_df['code_level'],
                self.inventory_df['Rd_2025'],
                self.inventory_df['Rd_SEG'])]

        self.inventory_df["SEG_postcap_to_yield_ductility"] = [
            (
                ductility.estimate_SEG_postcap(lfrs=sfrs[0], number_of_stories=nst, code_level=cdlvl[0], Rd_2025=Rd_cur[0], Rd_historical=Rd_hist[0]),
                ductility.estimate_SEG_postcap(lfrs=sfrs[1], number_of_stories=nst, code_level=cdlvl[1], Rd_2025=Rd_cur[1], Rd_historical=Rd_hist[1]),
            )

            for sfrs, nst, cdlvl, Rd_cur, Rd_hist in zip(
                self.inventory_df['LFRS'], 
                self.inventory_df['n_stories'],
                self.inventory_df['code_level'],
                self.inventory_df['Rd_2025'],
                self.inventory_df['Rd_SEG'])]

        self.inventory_df["SEG_residual_strength_ratio"] = [
                (
                    ductility.estimate_SEG_residual(lfrs=sfrs[0], number_of_stories=nst),
                    ductility.estimate_SEG_residual(lfrs=sfrs[1], number_of_stories=nst),
                )
    
                for sfrs, nst in zip(
                    self.inventory_df['LFRS'], 
                    self.inventory_df['n_stories']
                    )]
            

    def determine_seismic_hazard_params(self, year, site_class, location):
        '''
        Temporary holder function to determine seismic hazard.
        
        If available, read it. If not, default to Vancouver
        '''
        if year >= 2025:
            if location == 'vancouver_city_hall':
                return self._get_vancouver_hazard_post2020(
                    hazard_df=self.VANCOUVER_CITY_HALL_DESIGN_HAZARD_2025, 
                    site_class=site_class)
            elif location == 'vancouver_granville41':
                return self._get_vancouver_hazard_post2020(
                    hazard_df=self.VANCOUVER_GRANVILLE41_DESIGN_HAZARD_2025, 
                    site_class=site_class)
        elif year > 2015:
            if location == 'vancouver_city_hall':
                return self._get_vancouver_hazard_post2020(
                    hazard_df=self.VANCOUVER_CITY_HALL_DESIGN_HAZARD_2020, 
                    site_class=site_class)
            elif location == 'vancouver_granville41':
                return self._get_vancouver_hazard_post2020(
                    hazard_df=self.VANCOUVER_GRANVILLE41_DESIGN_HAZARD_2020, 
                    site_class=site_class)
        else:
            if location == 'vancouver_city_hall':
                return self._get_vancouver_hazard_pre2020(year, loc='city_hall')
            elif location == 'vancouver_granville41':
                return self._get_vancouver_hazard_pre2020(year, loc='granville_41')
            else:
                raise ValueError(
                    "Unsupported analysis location."
                )

    def _get_vancouver_hazard_pre2020(self, year, loc='city_hall'):
        '''
        Returns the site-specific hazard parameters for Vancouver, British Columbia.

        This code has 3 eras:
            Seismic Zone era, where only 4 distinct zones were identified, leading to 
            different multipliers on the base shear.

            Za_Zv_era, where calculation was based on acceleration and velocity ratios 
            per zone.

            Early and mid site-specific era, which tabulated spectral accelerations 
            pre-adjustments for site effects (Fa, Fv), which are handled
            within the Vs calculators.

        Parameters
        ----------
        year: int
            NBCC year, redirects to correct set of parameters
        loc: str
            'city_hall' and 'granville_41' are supported. Return hazard at site.
        Returns
        -------
        dict: 
            Dictionary containing relevant seismic hazard parameters
        '''

        seismic_zone_era = [1941, 1953, 1960, 1965, 1970, 1975, 1977, 1980]
        za_zv_era = [1985, 1990, 1995]
        early_site_era = [2005, 2010]
        mid_site_era = [2015]

        if loc == 'city_hall':
            if year in seismic_zone_era:
                seismic_hazard_params = {
                    'seismic_zone': 3
                }
            elif year in za_zv_era:
                seismic_hazard_params = {
                    'Za' : 4,
                    'Zv' : 4,
                    'v_ratio' : 0.20
                }
            elif year in early_site_era:
                seismic_hazard_params = {
                    'Sa_0p2' : 0.94,
                    'Sa_0p5' : 0.64,
                    'Sa_1p0' : 0.33,
                    'Sa_2p0' : 0.17,
                    'Sa_pga' : 0.46,
                }
            elif year in mid_site_era:
                seismic_hazard_params = {
                    'Sa_0p2' : 0.848,
                    'Sa_0p5' : 0.751,
                    'Sa_1p0' : 0.425,
                    'Sa_2p0' : 0.257,
                    'Sa_5p0' : 0.080,
                    'Sa_10p0': 0.029,
                    'Sa_pga' : 0.369,
                    'Sa_pgv' : 0.553,
                }

        elif loc == 'granville_41':
            if year in seismic_zone_era:
                seismic_hazard_params = {
                    'seismic_zone': 3
                }
            elif year in za_zv_era:
                seismic_hazard_params = {
                    'Za' : 4,
                    'Zv' : 4,
                    'v_ratio' : 0.20
                }
            elif year in early_site_era:
                seismic_hazard_params = {
                    'Sa_0p2' : 0.95,
                    'Sa_0p5' : 0.65,
                    'Sa_1p0' : 0.34,
                    'Sa_2p0' : 0.17,
                    'Sa_pga' : 0.47,
                }
            elif year in mid_site_era:
                seismic_hazard_params = {
                    'Sa_0p2' : 0.863,
                    'Sa_0p5' : 0.765,
                    'Sa_1p0' : 0.432,
                    'Sa_2p0' : 0.261,
                    'Sa_5p0' : 0.081,
                    'Sa_10p0': 0.029,
                    'Sa_pga' : 0.375,
                    'Sa_pgv' : 0.563,
                }
        return seismic_hazard_params

    def _get_vancouver_hazard_post2020(self, hazard_df, site_class):
        '''
        Use the appropriate pre-calculated site-specific Sa parameters depending on site class

        Post-2020, Fa and Fv coefficients were no longer used, but each location had
        pre-calculated values tabulated and available at NRC Seismic Hazard Data 
        repository.
        Parameters
        ----------
        hazard_df: pd.DataFrame
            Cleaned hazard DataFrame read from the Seismic Hazard Data for the specific location
            Accessible from https://doi.org/10.4224/nqzr-dz38.

            Header row must be the Site Designation row.

        site_class: str
            Site class letter A through E
        
        Returns
        -------
        dict: 
            Dictionary containing relevant seismic hazard parameters
        '''
        site_designation = 'X' + str(site_class)
        seismic_hazard_params = {
            'Sa_0p2' : hazard_df.at[site_designation, '2%/50 Sa(0.2)'],
            'Sa_0p5' : hazard_df.at[site_designation, '2%/50 Sa(0.5)'],
            'Sa_1p0' : hazard_df.at[site_designation, '2%/50 Sa(1.0)'],
            'Sa_2p0' : hazard_df.at[site_designation, '2%/50 Sa(2.0)'],
            'Sa_5p0' : hazard_df.at[site_designation, '2%/50 Sa(5.0)'],
            'Sa_10p0': hazard_df.at[site_designation, '2%/50 Sa(10.0)'],
            'Sa_pga' : hazard_df.at[site_designation, '2%/50  PGA'],
            'Sa_pgv' : hazard_df.at[site_designation, '2%/50  PGV'],
        }

        return seismic_hazard_params

# TODO: document that this has not accounted for low-seismic exemptions often seen in NBCC     
# TODO: raise flag if irregularity and post-disaster

        


### validation/assertions



