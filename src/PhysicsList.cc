#include "PhysicsList.hh"

PhysicsList::PhysicsList()
{
    RegisterPhysics (new G4EmStandardPhysics_option4());
    //RegisterPhysics (new G4QPhotoNuclearPhysics());
    RegisterPhysics (new G4OpticalPhysics());
}

PhysicsList::~PhysicsList()
{}