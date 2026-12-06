#ifndef RUN_ACTION_HH
#define RUN_ACTION_HH

#include "G4UserRunAction.hh"
#include "G4Accumulable.hh"
#include "globals.hh"

class G4Run;

// RunAction manages two outputs per run:
//   1. spice_output_h1_Edep.csv  — energy-deposit histogram (G4AnalysisManager)
//   2. outputlog.txt             — hit counts (for efficiency_scan.py)
//      Line 1: electrons that reached the detector (geometric efficiency upper bound)
//      Line 2: events whose total Si deposit fell within the full-energy window
//              of the gun's source energy (full-energy efficiency)
class RunAction : public G4UserRunAction
{
public:
    RunAction();
    ~RunAction() override;

    void BeginOfRunAction(const G4Run*) override;
    void EndOfRunAction(const G4Run*) override;

    // Called from SensitiveDetector (AddHit) and EventAction (AddFullEnergyHit)
    // — thread-safe via G4Accumulable
    void AddHit()           { fHitCount        += 1; }
    void AddFullEnergyHit() { fFullEnergyCount += 1; }

private:
    G4Accumulable<G4int> fHitCount;        // reached detector
    G4Accumulable<G4int> fFullEnergyCount; // total event deposit within full-energy window
};

#endif // RUN_ACTION_HH
