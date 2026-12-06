#include "RunAction.hh"
#include "G4AnalysisManager.hh"
#include "G4AccumulableManager.hh"
#include "G4Run.hh"
#include "G4SystemOfUnits.hh"
#include <fstream>

RunAction::RunAction()
    : G4UserRunAction(), fHitCount("HitCount", 0), fFullEnergyCount("FullEnergyCount", 0)
{
    G4AccumulableManager::Instance()->Register(fHitCount);
    G4AccumulableManager::Instance()->Register(fFullEnergyCount);

    // Create histogram on construction so the master thread can merge workers.
    // H1[0]: energy deposit in the Si detector
    //   200 bins, 0–2 MeV (covers conversion electrons up to ~1.5 MeV)
    auto* analysis = G4AnalysisManager::Instance();
    analysis->SetDefaultFileType("csv");
    analysis->SetVerboseLevel(0);
    analysis->CreateH1("Edep",
                       "Energy deposit in Si detector;E_{dep} (MeV);Counts",
                       200, 0., 2.0);
}

RunAction::~RunAction() {}

void RunAction::BeginOfRunAction(const G4Run*)
{
    G4AccumulableManager::Instance()->Reset();

    auto* analysis = G4AnalysisManager::Instance();
    analysis->OpenFile("spice_output");
}

void RunAction::EndOfRunAction(const G4Run* run)
{
    G4AccumulableManager::Instance()->Merge();

    auto* analysis = G4AnalysisManager::Instance();
    analysis->Write();
    analysis->CloseFile();

    G4int nEvents   = run->GetNumberOfEvent();
    G4int nHits     = fHitCount.GetValue();
    G4int nFullE    = fFullEnergyCount.GetValue();
    G4double eff    = (nEvents > 0) ? 100.0 * nHits  / nEvents : 0.0;
    G4double effFE  = (nEvents > 0) ? 100.0 * nFullE / nEvents : 0.0;

    G4cout << "\n------------------------------------------" << G4endl
           << " Events fired     : " << nEvents             << G4endl
           << " Reached detector : " << nHits               << G4endl
           << " Geometric eff    : " << eff    << " %"      << G4endl
           << " Full-energy hits : " << nFullE              << G4endl
           << " Full-energy eff  : " << effFE  << " %"      << G4endl
           << " Spectrum         : spice_output_h1_Edep.csv" << G4endl
           << "------------------------------------------\n" << G4endl;

    // Two integers on separate lines: efficiency_scan.py reads line 1 (geometric)
    // and line 2 (full-energy: total per-event Si deposit within the
    // full-energy window of the source energy, set in EventAction::EndOfEventAction)
    std::ofstream log("outputlog.txt");
    log << nHits  << "\n"
        << nFullE << "\n";
}
