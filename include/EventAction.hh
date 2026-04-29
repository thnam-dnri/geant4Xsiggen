#pragma once

#include <G4UserEventAction.hh>

#include <string>
#include <vector>

class G4Event;
class G4GenericMessenger;

class EventAction final : public G4UserEventAction {
 public:
  EventAction();
  ~EventAction() override;

  void BeginOfEventAction(const G4Event* event) override;
  void EndOfEventAction(const G4Event* event) override;

  void AddEdep(double edep) { fEdep += edep; }
  void AddHit(
      double x_mm,
      double y_mm,
      double z_mm,
      double edep_keV,
      int track_id,
      int parent_id,
      std::string process);

 private:
  struct HitRow {
    double x_mm;
    double y_mm;
    double z_mm;
    double edep_keV;
    int track_id;
    int parent_id;
    std::string process;
  };

  int fEventId = -1;
  double fEdep = 0.0;
  std::vector<HitRow> fHits;

  G4GenericMessenger* fMessenger = nullptr;
  double fSaveMinEdepKeV = 50.0;
  double fSaveMaxEdepKeV = -1.0;
  int fSaveRawLabel = -1;
};
