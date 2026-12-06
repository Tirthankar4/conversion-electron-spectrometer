#include "SensitiveDetector.hh"
#include "RunAction.hh"
#include "G4AnalysisManager.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4Track.hh"
#include "G4TouchableHistory.hh"
#include "G4TouchableHandle.hh"

SensitiveDetector* SensitiveDetector::fInstance = nullptr;

SensitiveDetector::SensitiveDetector(G4String name)
    : G4VSensitiveDetector(name), fEdepEvent(0.), fPrimaryReachedDetector(false)
{
    fInstance = this;
}

SensitiveDetector::~SensitiveDetector()
{}

G4bool SensitiveDetector::ProcessHits(G4Step *step, G4TouchableHistory *)
{
    G4double edep = step->GetTotalEnergyDeposit();

    // Sum every step's deposit in all seven Si modules for this event, across
    // all tracks (primary + secondaries/backscatter).  The modules share this
    // sensitive detector, so this is the total-array add-back energy used for
    // the requested overall efficiency; no individual spectra are produced.
    fEdepEvent += edep;

    // Count an event once when its primary first enters any Si module.  This
    // prevents a scattered primary crossing more than one module from being
    // counted multiple times in the total-array geometric efficiency.
    G4StepPoint* pre = step->GetPreStepPoint();
    if (!fPrimaryReachedDetector && step->GetTrack()->GetParentID() == 0
        && pre->GetStepStatus() == fGeomBoundary) {
        fPrimaryReachedDetector = true;
        auto* runAction = static_cast<RunAction*>(
            const_cast<G4UserRunAction*>(
                G4RunManager::GetRunManager()->GetUserRunAction()));
        if (runAction) runAction->AddHit();
    }

    G4AnalysisManager::Instance()->FillH1(0, edep);

    return true;
}
