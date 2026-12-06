#ifndef DETECTOR_CONSTRUCTION_HH
#define DETECTOR_CONSTRUCTION_HH

#include "G4VUserDetectorConstruction.hh"
#include "G4VPhysicalVolume.hh"
#include "G4SystemOfUnits.hh"
#include "G4Box.hh"
#include "G4Tubs.hh"
#include "G4Cons.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4LogicalVolume.hh"


// Magnetic field navigation
#include "G4Cache.hh"
#include "G4MagneticField.hh"
#include "G4FieldManager.hh"
#include "G4TransportationManager.hh"


class DetectorConstruction : public G4VUserDetectorConstruction
{
private:
    G4LogicalVolume *logicDetector;
    G4Cache<G4MagneticField*> fField;

public:
    DetectorConstruction();
    ~DetectorConstruction();
    void ConstructSDandField();
    virtual G4VPhysicalVolume *Construct();
};

#endif // DETECTOR_CONSTRUCTION_HH
