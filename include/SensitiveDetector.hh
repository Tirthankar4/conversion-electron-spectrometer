#ifndef SENSITIVE_DETECTOR_HH
#define SENSITIVE_DETECTOR_HH

#include "G4VSensitiveDetector.hh"
#include "globals.hh"

class SensitiveDetector : public G4VSensitiveDetector
{
public:
    SensitiveDetector(G4String SDname);
    ~SensitiveDetector();

    virtual G4bool ProcessHits(G4Step *step, G4TouchableHistory *ROhist) override;

    // Per-event accumulator, driven by EventAction::BeginOfEventAction /
    // EndOfEventAction. (G4VSensitiveDetector::Initialize/EndOfEvent are not
    // invoked in this build for an SD with no registered hits collection, so
    // the per-event lifecycle is managed explicitly via EventAction instead.)
    void ResetEdep() { fEdepEvent = 0.; fPrimaryReachedDetector = false; }
    G4double GetEdep() const { return fEdepEvent; }

    // Direct pointer to the single SD instance, set on construction. Only
    // ever one instance exists in this sequential simulation, so this is
    // simpler and more robust than path-based G4SDManager::FindSensitiveDetector
    // lookups (which require the exact internal tree path string).
    static SensitiveDetector* Instance() { return fInstance; }

private:
    // Total energy deposited in the seven Si modules for the event currently
    // being processed, summed across every track/step (primary +
    // secondaries).  This is the total-array add-back energy.
    G4double fEdepEvent;
    G4bool fPrimaryReachedDetector;

    static SensitiveDetector* fInstance;
};

#endif // SENSITIVE_DETECTOR_HH
