#include "EventAction.hh"
#include "SensitiveDetector.hh"
#include "RunAction.hh"
#include "G4Event.hh"
#include "G4PrimaryVertex.hh"
#include "G4PrimaryParticle.hh"
#include "G4RunManager.hh"
#include <cmath>

// Full-energy window: total event deposit must fall within +/-5% of the
// primary's source energy. Matches the SPICE papers' "full-energy peak"
// concept (a window around the nominal energy) without a per-event
// resolution model.
namespace { constexpr G4double kFullEnergyWindow = 0.05; }

EventAction::EventAction()
    : G4UserEventAction()
{}

EventAction::~EventAction()
{}

void EventAction::BeginOfEventAction(const G4Event*)
{
    if (!fSD) fSD = SensitiveDetector::Instance();
    if (fSD) fSD->ResetEdep();
}

void EventAction::EndOfEventAction(const G4Event* event)
{
    if (!fSD) return;

    G4double e0 = 0.;
    G4PrimaryVertex* vertex = event->GetPrimaryVertex(0);
    if (vertex && vertex->GetPrimary(0)) {
        e0 = vertex->GetPrimary(0)->GetKineticEnergy();
    }

    G4double edep = fSD->GetEdep();

    if (e0 > 0. && std::abs(edep - e0) <= kFullEnergyWindow * e0) {
        auto* runAction = static_cast<RunAction*>(
            const_cast<G4UserRunAction*>(
                G4RunManager::GetRunManager()->GetUserRunAction()));
        if (runAction) runAction->AddFullEnergyHit();
    }
}
