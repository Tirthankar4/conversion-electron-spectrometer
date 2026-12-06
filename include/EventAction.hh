#ifndef EVENT_ACTION_HH
#define EVENT_ACTION_HH

#include "G4UserEventAction.hh"
#include "globals.hh"

class SensitiveDetector;

// Drives the per-event full-energy classification: resets the SD's deposit
// accumulator at the start of each event, then at the end compares the
// total Si deposit against the primary's known source energy (read directly
// off the G4Event, not cached) to decide whether the event lands in the
// full-energy window.
class EventAction : public G4UserEventAction
{
public:
    EventAction();
    ~EventAction() override;

    void BeginOfEventAction(const G4Event*) override;
    void EndOfEventAction(const G4Event*) override;

private:
    SensitiveDetector* fSD = nullptr; // resolved lazily on first use
};

#endif // EVENT_ACTION_HH
